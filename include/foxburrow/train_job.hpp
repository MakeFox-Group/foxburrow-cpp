#pragma once

// LoRA training as queued work. A TrainJob is a GenerateJob whose request is
// the clean base model: host preparation, component identity, pipelines and
// stage plans are the ones generation uses, so the frozen base is the same
// shared resident copy and is funded by the same plans. What training adds is
// its own stage graph (dataset preparation, latent and text caches, optimizer
// segments, export) and the host-side state those stages hand to each other.

#include "foxburrow/failure.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/stage_resource_plan.hpp"
#include "foxburrow/train_adapter.hpp"

#include <nlohmann/json.hpp>
#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <thread>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace foxburrow {

struct PreparedSdxlPrompts;
struct PreparedAnimaText;

struct TrainAdapterSpec {
    std::string type = "lora";             // lora | locon | loha | lokr
    int rank = 16;
    double alpha = 16.0;
    bool rslora = false;                   // scale = alpha / sqrt(rank)
    bool dora = false;                     // learned per-output magnitude
    int lokr_factor = 8;
    // Which base modules receive an adapter: attn, ff, proj, and for SDXL
    // conv (the residual blocks' and resamplers' convolutions; a low-rank
    // pair with the layer's own kernel, lora and locon types only) and te
    // (both text encoders' attention and MLP linears; they then run inside
    // every step instead of being cached); for Anima llm (the linears of the
    // DiT's LLM adapter blocks, which likewise then runs inside every step).
    std::vector<std::string> targets{"attn", "ff", "proj"};
    int conv_rank = 0;                     // 0 = rank
    double conv_alpha = 0.0;               // 0 = alpha
    // LoRA+: the up (B) matrices of lora / locon adapters train at this
    // multiple of their rate (the paper's 16 is its recommendation; kohya's
    // loraplus_lr_ratio). 1 = off.
    double loraplus_ratio = 1.0;
    // Dropout of lora / locon adapters while they train (sd-scripts'
    // rank_dropout and module_dropout). Every step draws anew, from the
    // step's seed: each rank of each adapter is left out with probability
    // rank_dropout (and the adapter's scale is 1 / (1 - rank_dropout), so
    // what the layer adds is unchanged on average: up to ten times at the
    // largest rate allowed), and each adapter as a whole with probability
    // module_dropout. A rank left out neither acts nor learns in that step.
    // One draw a step, shared by the samples of its batch (sd-scripts draws
    // the ranks per sample; at batch 1 they are the same). Not with DoRA.
    // Previews and the exported file use every rank at the request's scale.
    // 0 = off.
    double rank_dropout = 0.0, module_dropout = 0.0;
};

struct TrainOptimizerSpec {
    // adamw | adamw_schedulefree | prodigy | prodigy_schedulefree | adopt |
    // adafactor | came
    std::string name = "adamw";
    double lr = 1e-4;                      // prodigy: a multiplier of its own step size, normally 1
    double te_lr = 0.0;                    // text-encoder adapters' rate; 0 = lr
    double llm_lr = 0.0;                   // Anima LLM-adapter adapters' rate; 0 = lr
    double weight_decay = 0.01;
    // Defaults are AdamW's; a request that leaves them out gets the named
    // optimizer's own (ADOPT: beta2 0.9999, eps 1e-6; Adafactor and CAME:
    // eps 1e-30). Adafactor has no beta1 and derives beta2 from the step.
    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    // CAME: the instability average and its regulariser. Adafactor / CAME:
    // the root-mean-square a tensor's update is clipped to, and Adafactor's
    // decay exponent (beta2_t = 1 - t^decay_rate).
    double beta3 = 0.9999, eps2 = 1e-16;
    double clip_threshold = 1.0, decay_rate = -0.8;
    std::string schedule = "cosine";       // constant | cosine | linear (schedule-free: warmup only)
    int warmup_steps = 0;
    int restarts = 1;                      // cosine: this many full decays over the run, each from lr
    double max_grad_norm = 1.0;            // 0 disables clipping
    // Prodigy (names as in the reference implementation).
    double d0 = 1e-6, d_coef = 1.0;
    double growth_rate = 0.0;              // 0 = unlimited
    bool bias_correction = false, safeguard_warmup = false;
    // The request's `ema`: an exponential average of the weights an
    // inference reads, kept beside them and updated after every taken step
    // with decay min(ema_decay, (1 + t) / (10 + t)). Previews and the
    // exported file then use the average. 0 = none.
    double ema_decay = 0.0;
};

struct TrainNoiseSpec {
    double offset = 0.0;                   // noise offset: per-channel constant added to the noise
    // Multi-resolution ("pyramid") noise: this many coarser noise fields are
    // upsampled onto the noise, each weighted discount^level; 0 = off.
    int multires_iterations = 0;
    double multires_discount = 0.3;
    // SDXL, epsilon models: input perturbation (Ning et al. 2023; sd-scripts'
    // ip_noise_gamma, typically 0.1). The model is shown its input noised
    // with n + gamma * xi and still asked for n, so that it learns to
    // correct the error its own earlier sampling steps leave. 0 = off.
    double input_perturbation = 0.0;
    double min_snr_gamma = 5.0;            // SDXL; 0 disables
    double p2_gamma = 0.0;                 // SDXL: P2 weighting (1 + SNR)^-gamma in min-SNR's place; 0 = off
    // What an element's error costs: l2 | l1 | huber | smooth_l1 (train_loss.hpp).
    // The Huber kinds' threshold follows the sample's noise level by
    // huber_schedule: constant | snr (SDXL, its default) | exponential (Anima,
    // its default); see StepLoss in train_stages.cpp.
    std::string loss = "l2";
    std::string huber_schedule = "constant";
    double huber_c = 0.1, huber_scale = 1.0;
    // SDXL: uniform | logit_normal | cubic_high | cubic_low, over
    // [min_timestep, max_timestep) of the model's thousand levels (see
    // sdxl_training_timestep). Anima: sigmoid | uniform | shift | flux_shift |
    // logit_normal | mode. The first four draw the noise level directly
    // (flux_shift shifts by the batch's latent area); the last two draw one of
    // the model's thousand shifted training levels with that density.
    std::string timestep = "uniform";
    int min_timestep = 0, max_timestep = 1000;   // SDXL
    double sigmoid_scale = 1.0;            // Anima sigmoid / shift / flux_shift samplers
    // Anima flow shift ("shift", "logit_normal", "mode"; 3 unless the request
    // says otherwise). SDXL: the timestep density's shift, 1 (none) unless
    // the request says otherwise.
    double shift = 3.0;
    double logit_mean = 0.0, logit_std = 1.0;   // "logit_normal"
    double mode_scale = 1.29;              // Anima "mode"
    std::string weighting = "none";        // Anima loss weight by noise level: none | sigma_sqrt | cosmap
    // SDXL. Debiased estimation weighs a sample 1/sqrt(SNR) (epsilon) or
    // 1/(SNR + 1) (v). `v_pred_like_loss` adds that fraction of the loss as a
    // v-prediction objective would weigh it, to an epsilon model's loss;
    // `scale_v_pred_loss` weighs a v model's loss as an epsilon objective would.
    bool debiased = false;
    double v_pred_like_loss = 0.0;
    bool scale_v_pred_loss = false;
};

// A preview image rendered inside the training job with the adapter applied
// (and, for the baseline set, without it), so a run can be judged without
// installing its file anywhere.
struct TrainSample {
    std::string prompt, negative;
    int width = 1024, height = 1024;
    int steps = 24;
    double cfg = 5.0;
    std::uint64_t seed = 0;
};

struct TrainParams {
    // The namespace of the client that sent it (model_registry.hpp "NAMESPACES"): its init LoRA is
    // that client's to see, and its saves go in that namespace's private LoRAs.
    std::string ns;
    ModelFamily family = ModelFamily::SDXL;
    std::string model;                     // base checkpoint short name
    std::string model_sha256;              // the base file the client chose (empty: any)
    // The request lists its pictures (its dataset.images), each a file of
    // its own on this burrow (train_picture_path). This is the hash of that
    // list: the dataset's name wherever one is recorded.
    std::string dataset_sha256;
    std::string output_name;               // file stem of the result
    // CONTINUING A LoRA: the full sha256 of a private LoRA on this burrow whose
    // weights the adapter starts from, in place of a fresh initialisation. It
    // must have this request's adapter (type, rank, targets): each trained
    // tensor is taken from the tensor of the same name and shape. The
    // optimizer starts anew.
    std::string init_lora;
    // Also save the LoRA at every preview epoch (as a private LoRA, announced
    // by a `train_checkpoint` frame), so an earlier epoch can be chosen.
    bool save_epoch_loras = false;
    TrainAdapterSpec adapter;
    TrainOptimizerSpec optimizer;
    TrainNoiseSpec noise;
    int epochs = 10;
    // When set, the run is this many optimizer steps: as many epochs as that
    // takes, the last one cut short. `epochs` is then ignored.
    int max_steps = 0;
    // Loss weight of regularisation images. Each epoch uses as many of them
    // (cycled in manifest order) as it uses training images; 0 leaves them out.
    double prior_weight = 1.0;
    int repeats = 1;                       // default per-image repeats
    int batch = 1;
    int resolution = 1024;                 // bucket area is resolution^2
    // MULTI-RESOLUTION TRAINING: every image is trained at each of these
    // (its own bucket and latent at each), so an epoch is the dataset once
    // per resolution, as the reference trainers that have it count one. The
    // request's `resolutions`; without it, `resolution` alone. `resolution`
    // is then the largest of them (a request that names both names that
    // one), and is what the bucket range and the previews' default size are
    // stated for.
    std::vector<int> resolutions;
    int bucket_min = 512, bucket_max = 2048;   // at `resolution`; in proportion at the others
    int bucket_step = 0;                   // pixels between bucket widths; 0 = the model's pixel grid
    bool flip = false;
    std::string trigger;                   // prepended to every caption, never shuffled
    bool shuffle_tags = true;
    int keep_tokens = 0;                   // leading tags (after the trigger) kept in place
    // Tag captions are put in the order Anima's own captions had: quality /
    // meta / year / safety tags, the subject count, the trigger, then the
    // general tags (train_caption_variants). The request's caption.sections,
    // off unless it asks.
    bool caption_sections = false;
    int caption_variants = 4;              // shuffled variants cached per image
    // Which of an image's captions train it: "tags" (its tag captions,
    // shuffled), "natural" (its sentences, as written) or "both" (variants
    // alternate between the two).
    std::string caption_mode = "tags";
    double caption_dropout = 0.05;
    // Mean share of a tag caption's tags a shuffled variant leaves out (each
    // variant draws its own rate between none and twice this); 0 = none.
    double tag_dropout = 0.0;
    int max_chunks = 3;                   // SDXL: 77-token chunks per caption
    std::uint64_t seed = 0;
    // The same request trains to the same bytes: operators with a choice
    // take their order-independent variant (train::DeterministicScope). The
    // steps a run takes are fixed by `seed` either way.
    bool deterministic = false;
    // The frozen base may stay fp8 where the burrow keeps it so. A request
    // that says no is refused by a burrow whose base is fp8.
    bool allow_fp8_base = true;
    int segment_steps = 0;                 // 0 = from [training] / observed step time
    // HELD-OUT VALIDATION (the request's validation.images): this many of the
    // dataset's images, chosen by the seed and never regularisation images,
    // are kept out of training, and the plain squared error on them is
    // measured at fixed noise levels with fixed noise: before the first
    // step, wherever a preview set is due, and after the last step (a
    // `train_validation` frame each). A loss that turns upward while the
    // training loss still falls is the run memorising its pictures. 0 = none.
    // The levels are shares of the noise range: Anima's noise level itself,
    // SDXL's training timestep over its thousand.
    int validation_images = 0;
    std::vector<double> validation_levels{0.2, 0.4, 0.6, 0.8};
    // MASKED LOSS (the request's mask.source): each picture's loss counts in
    // full where its mask is set and at `mask_unmasked_weight` elsewhere, so a
    // run learns what the mask covers and little of the rest.
    //   none     no mask (the default): the loss as it always was, bit for bit.
    //   alpha    the mask is the picture's own alpha channel: what its maker
    //            left transparent is not learned. A picture without one is
    //            trained whole. (A bot that wants the subject learned and not
    //            the background has its pictures' backgrounds removed as
    //            ordinary jobs, on any burrow, and sends the result as their
    //            alpha: the burrow that trains makes no mask itself.)
    // A mask is a weight per latent position, the same for every channel: the
    // mean of the mask over that position's 8x8 pixels, then
    // unmasked + (1 - unmasked) * that. The loss is the plain mean over all
    // positions of weight times error (sd-scripts' masked loss: not divided
    // by the mask's area, so a picture that is mostly background pulls less).
    // Validation is measured unmasked, on the whole held-out picture.
    std::string mask_source = "none";
    double mask_unmasked_weight = 0.1;
    bool masked() const { return mask_source != "none"; }
    std::vector<TrainSample> samples;
    bool sample_baseline = true;           // also render every sample without the adapter
    int sample_every_epochs = 0;           // 0 = only after the last step
    // The request's resume.job, which is the claimed job's own id: go on from
    // the state this burrow committed for the job, if it has one (the claim
    // handler clears this when it has none, and the run starts from its
    // beginning or from the LoRA the request names). Empty = start fresh.
    std::string resume_job;
    // GOING ON FROM A LoRA, part-way through the schedule (the request's
    // start.step, with init_lora): the run's steps before `start_step` were
    // taken somewhere else and what they learned is that LoRA. This burrow
    // has no state of them, so the optimizer begins anew at that step: its
    // moments are not carried over. The schedule is the request's own (which
    // pictures, captions and noise each step uses, and the learning rate at
    // it), and the rate is brought up to it over `start_ramp_steps` steps,
    // as a warmup is. Ignored when this burrow has a committed state to
    // continue instead (resume). 0 = the run starts at its first step.
    std::int64_t start_step = 0;
    int start_ramp_steps = 0;
    // Digest of everything in the request that decides what a step does (the
    // request without `resume` and the previews). A committed state is only
    // continued by a request with the same digest.
    std::string request_digest;
};

TrainParams parse_train_params(const nlohmann::json& params);

// WHICH KEYS OF A TRAINING REQUEST WERE READ. Open one over a claim's params
// while they are parsed (parse_train_params, train_dataset_from_pictures, on
// this thread): every key those look up is noted, object by object. A key the
// request holds that nothing looked up was dropped without a word (a misspelt
// option trained with its default and reported success); refuse_unread() names
// them instead. Same rule as a generate's params (RequestParams, http_server.cpp).
class TrainRequestKeys {
public:
    explicit TrainRequestKeys(const nlohmann::json& params);
    ~TrainRequestKeys();
    TrainRequestKeys(const TrainRequestKeys&) = delete;
    TrainRequestKeys& operator=(const TrainRequestKeys&) = delete;

    // Throws std::runtime_error naming every key of the request (and of each
    // object in it that was read from) that nothing read. `read_elsewhere`:
    // top-level keys the caller reads itself.
    void refuse_unread(std::initializer_list<const char*> read_elsewhere) const;

    void note(const nlohmann::json& object, const char* name) { read_.emplace(&object, name); }
    void enter(const nlohmann::json& object, const char* path) { objects_.emplace(&object, path); }

private:
    const nlohmann::json& root_;
    TrainRequestKeys* previous_;
    std::set<std::pair<const nlohmann::json*, std::string>> read_;
    std::map<const nlohmann::json*, std::string> objects_;   // each object read from -> its path in the request
};

struct TrainImage {
    std::uint64_t length = 0;              // the size of the picture's file
    // The hash of the picture's encoded bytes, which names its file
    // (train_picture_path), as the claim's list names it.
    std::string sha256;
    int width = 0, height = 0;             // source pixels
    std::vector<std::string> captions;
    std::vector<std::string> natural;      // natural-language captions, for caption modes natural / both
    int repeats = 0;                       // 0 = TrainParams::repeats
    // Added to this image's normal draw before the sigmoid of Anima's
    // sigmoid / shift / flux_shift samplers: above 0 it trains noisier levels.
    double timestep_offset = 0.0;
    // A regularisation (prior-preservation) image: trained with its own
    // caption, without the trigger, at TrainParams::prior_weight.
    bool regularisation = false;
    // Held out for validation (TrainParams::validation_images): cached like
    // any image, in no step of the schedule.
    bool validation = false;
    int resolution = 0;                    // which of TrainParams::resolutions this entry is trained at
    int source = 0;                        // which image of the manifest this entry is (entries of one share it)
    int bucket = -1;
    int crop_left = 0, crop_top = 0;       // in the resized image, for SDXL size conditioning
    int resized_width = 0, resized_height = 0;
};

struct TrainBucket {
    int width = 0, height = 0;
    std::vector<int> images;
};

struct TrainStep {
    int epoch = 0;
    int bucket = 0;
    std::vector<int> images;
    std::vector<int> variants;             // caption variant per image; -1 = dropped (empty caption)
    std::vector<std::uint8_t> flipped;
    std::uint64_t seed = 0;
};

// The dataset as the claim lists it, bucketed, with the full deterministic
// step schedule. Built once at claim time from the list alone (no image
// decode), so the stage graph and every plan know their shapes.
struct TrainDataset {
    std::vector<TrainImage> images;
    std::vector<TrainBucket> buckets;
    std::vector<TrainStep> steps;
    int steps_per_epoch = 0;
    std::vector<int> validation;           // the entries held out for validation, in manifest order
};

// THE DATASET IS A LIST OF PICTURES. A claim lists its pictures (the request's
// dataset.images: each with its size in pixels, its captions and the sha256
// of the encoded picture). Each picture is a file of its own on this burrow, named by the
// hash of its bytes (<root>/pictures/<sha256>), sent once and found again by
// every later claim that lists it: a second run, a resumed one, a dataset with
// a few pictures changed. The hash is the picture's identity; nothing else is.
std::filesystem::path train_picture_path(const std::string& sha256);
// Which of these pictures this burrow does not hold (in the order asked, each
// once). A hash that is not one is an error.
std::vector<std::string> missing_train_pictures(const std::vector<std::string>& hashes);
// Keeps a picture under its hash. The bytes are written beside it first and
// hashed from the file: bytes that are not what `sha256` says are refused
// (std::runtime_error) and nothing is kept. One already held is left as it is.
void store_train_picture(const std::string& sha256, const std::uint8_t* data, std::size_t size);
// The dataset of a claim that lists its pictures. Every picture must be held
// (TrainPicturesMissing, saying how many are not, otherwise); each is marked
// as used now, which is what the retention sweep goes by.
struct TrainPicturesMissing : JobFailure {
    explicit TrainPicturesMissing(const std::string& message)
        : JobFailure(ErrorReason::TrainPicturesMissing, message) {}
};
TrainDataset train_dataset_from_pictures(const nlohmann::json& images, const TrainParams& params);
std::filesystem::path train_data_root();
void set_train_data_root(std::filesystem::path root);

// <root>/jobs/<job id>: where a job writes its previews, its trainable-state
// checkpoint and its result. The id comes from the claim, so it is checked to
// be a plain name (letters, digits, '-', '_') before it becomes a path.
std::filesystem::path train_job_directory(const std::string& job_id);

// A finished LoRA joins the burrow's private LoRAs of a namespace (ModelRegistry: under
// <loras>[/ns/<ns>]/private, usable as <lora:sha256=HEX:w>, listed nowhere) as
// <sha256>.safetensors, the name installed LoRAs carry, Ready when this returns (adopt_written).
// Returns the hash, or an empty string when this burrow has no private LoRA directory.
// set_private_lora_root: the LoRA directory private LoRAs go under (the primary one).
void set_private_lora_root(std::filesystem::path lora_dir);
std::string install_private_lora(const std::filesystem::path& source, const std::string& ns);
// Where a private LoRA of this hash belongs in a namespace, there or not (throws when this
// burrow has no private LoRA directory, or the hash is not one).
std::filesystem::path private_lora_destination(const std::string& sha256, const std::string& ns);

// Release of a job's files (owner decision 7). Each removes exact paths: the
// files the job recorded as it wrote them, then its two directories if empty.
void remove_train_job_files(const std::string& job_id, const std::vector<std::filesystem::path>& files);
// What a job that never reached its release left behind (a burrow restart, a
// result never acknowledged, a retryable failure never resumed): removes job
// directories whose newest file is older than `retention`, except those
// named live. Returns the number of files removed.
// Pictures (train_picture_path) go the same way, by when a claim last listed
// them, except those a live job reads.
std::size_t sweep_train_data(std::chrono::seconds retention, const std::set<std::string>& live_jobs,
                             const std::set<std::string>& live_pictures = {});

// Every trainable tensor is a slice of one flat fp32 vector, so the optimizer,
// the gradient buffer and both moments are single contiguous tensors: an
// optimizer step is a fixed handful of launches whatever the adapter count.
struct TrainSlot {
    std::string key;                       // file key, e.g. lora_unet_..._to_q.lora_down.weight
    std::vector<std::int64_t> shape;
    std::int64_t offset = 0;               // elements into the flat vector
    bool decay = true;
    // This tensor's learning rate as a multiple of the request's (a text
    // encoder's adapters train at optimizer.te_lr).
    double lr_scale = 1.0;
};

// Which frozen model of the family an adapter sits on.
enum class TrainComponent : int { Denoiser = 0, ClipL = 1, ClipG = 2, Qwen3 = 3 };

struct TrainAdapterEntry {
    TrainComponent component = TrainComponent::Denoiser;
    // Module path inside that component. CLIP-G keeps q, k and v as one fused
    // projection: its three adapters are named by the attention module's path
    // with "#q", "#k" or "#v" appended.
    std::string module;
    std::string stem;                      // file key stem
    std::int64_t in = 0, out = 0;          // the adapted layer's weight is [out, in]
    std::int64_t kernel = 0;               // convolution: [out, in, kernel, kernel]; 0 for a linear layer
    std::int64_t stride = 1, padding = 0, dilation = 1;   // convolution geometry
    train::Adapter::Kind kind = train::Adapter::Kind::Lora;
    double scale = 1.0;
    double alpha = 0.0;
    std::map<std::string, std::size_t> slots;   // role (down, up, magnitude, ...) -> TrainState::slots index
};

// Host masters. The host copy is the committed truth between segments: a
// segment uploads it, steps, and writes it back before it publishes.
struct TrainState {
    std::vector<TrainSlot> slots;
    std::vector<TrainAdapterEntry> adapters;
    std::int64_t numel = 0;
    torch::Tensor params, m, v;            // CPU fp32 [numel]
    // What an optimizer keeps beyond two moments (train::optimizer_layout).
    // adamw, adopt: nothing.
    // adamw_schedulefree: `m` is its z sequence; scalars {weight_sum, lr_max}.
    // prodigy: aux {s, p0}; scalars {d, d_max, d_numerator}.
    // prodigy_schedulefree: `m` is its z sequence; aux {s, p0} (used at every
    // 11th element of each tensor); scalars {d, d_numerator, weight_sum}.
    // adafactor: aux {row, column statistics}. came: `m` is its first moment;
    // aux {row, column statistics, instability row, instability column}.
    std::vector<torch::Tensor> aux;        // CPU fp32, lengths per optimizer
    std::vector<double> scalars;
    torch::Tensor ema;                     // CPU fp32 [numel]; only with optimizer.ema_decay
    std::int64_t step = 0;                 // committed optimizer steps
    // The step at which the optimizer's moments were empty: 0 for a run from
    // its beginning, the step it goes on from for one that continues an
    // epoch's LoRA with a cold optimizer (`start.step`). The optimizer's own
    // clock (bias corrections, the first-step seeding, the decays that depend
    // on its age) counts from here; the learning-rate schedule counts from 0.
    std::int64_t optimizer_born = 0;
    // The steps over which the learning rate is brought up from there
    // (`start.ramp_steps`; 0: none).
    std::int64_t optimizer_ramp = 0;
    double loss_scale = 65536.0;           // fp16 dynamic loss scale
    int scale_growth = 0;                  // consecutive finite steps since the last change
    double loss_ema = 0.0;
    bool initialised = false;
};

// THE FILE WORK OF A RUN, DONE BESIDE ITS TRAINING. A segment does not stop at
// an epoch's end to write that epoch's LoRA, nor at a commit to write the
// run's state: it hands the state it has just committed to this (the host
// master is replaced at a commit, never written into, so what was handed over
// stays as it was) and goes on with the next step. One thread, one piece of
// work at a time, in the order given. A state write that has not started when
// the next one arrives is dropped for it: only the newest is of use.
class TrainSaver {
public:
    TrainSaver();
    ~TrainSaver();   // finishes what was given, then stops
    TrainSaver(const TrainSaver&) = delete;
    TrainSaver& operator=(const TrainSaver&) = delete;
    // `replaces`: a piece still waiting under the same name is dropped for
    // this one. Empty: every piece is done.
    void post(std::function<void()> work, const std::string& replaces = {});
    // Returns once everything given so far is done.
    void drain();

private:
    // Shared with the thread: a piece of work may hold the last reference to
    // the job that owns this object, so this object may be destroyed on its
    // own thread, which then cannot be joined and goes on to its end alone.
    struct State;
    std::shared_ptr<State> state_;
    std::thread thread_;
};

// Host-side working set of one training attempt.
struct TrainRun {
    std::mutex mu;
    // Set by a `train_pause` frame: the segment that is running stops at its
    // next step, writes the LoRA as it stands (announced as the checkpoint
    // "paused") and ends the job.
    std::atomic<bool> pause_requested{false};
    // (made by the first segment that has something to hand over)
    std::shared_ptr<TrainSaver> saver;
    // Every LoRA this attempt has saved and announced, in order (guarded by
    // mu): said again to a bot that claims the job a second time, which was
    // away when some of them were announced.
    struct Saved {
        std::string tag, sha256;
        int epoch = 0;
        std::int64_t step = 0;
        std::size_t bytes = 0;
    };
    std::vector<Saved> saved;
    // E40 (guarded by mu): the block sizes the last graph segment's real pool held and its plan's simulation never
    // grew at all; the next segment traces their growth in its graph pool (Arena::trace_pool_growth), so the
    // allocation is named. (A size the simulation also grew is not traced: which growth is the extra no order says.)
    std::vector<std::pair<std::size_t, std::size_t>> unsimulated_pool;   // ((bytes, the plan's growths of it))
    std::shared_ptr<const TrainDataset> dataset;
    // Per image, in bucket geometry. Pixels are dropped once their latent exists.
    std::vector<torch::Tensor> pixels;     // uint8 [H, W, 3]
    std::vector<torch::Tensor> latents;    // [C, h, w], inference dtype, CPU
    std::vector<torch::Tensor> latents_flipped;   // only when flip augmentation is on
    // A masked run (TrainParams::masked): per image the loss weight of every
    // latent position, fp32 [h, w] on the host, already unmasked + (1 -
    // unmasked) * coverage. An undefined entry is a picture trained whole
    // (alpha: it has no alpha channel). Flipped at the step when the latent is.
    std::vector<torch::Tensor> masks;
    std::shared_ptr<const PreparedSdxlPrompts> sdxl_prompts;   // token preparation of every caption
    // Per image per caption variant; index caption_variants is the empty caption.
    struct TextRow { torch::Tensor sequence, pooled, extra; };
    std::vector<std::vector<TextRow>> text;
    TextRow empty_text;
    std::vector<std::vector<std::string>> caption_variants;   // per image
    // Anima: token preparation of every distinct prompt, the prompt index of
    // each caption variant / the empty caption / each preview prompt, and the
    // text-encoder rows awaiting the DiT's adapter (dropped once the contexts
    // in `text` exist).
    std::shared_ptr<const PreparedAnimaText> anima_prompts;
    std::vector<std::vector<std::size_t>> anima_variant_prompt;   // per image per variant
    std::size_t anima_empty_prompt = 0;
    std::vector<std::pair<std::size_t, std::size_t>> anima_sample_prompt;   // positive, negative
    // A prompt's text rows: the Qwen3 hidden states `qh` (a frozen text
    // encoder: the text cache stage's), or its Qwen3 token ids `ids` (int64
    // [1, Nq]) when the request trains the text encoder and it runs inside
    // every step; and the T5 ids and their weights either way.
    struct AnimaTextRow { torch::Tensor qh, t5, t5w, ids; };
    std::vector<AnimaTextRow> anima_text_rows;   // per prompt index
    struct SampleText { TextRow positive, negative; };
    std::vector<SampleText> sample_text;   // per TrainParams::samples entry
    std::vector<std::filesystem::path> files;   // every file this attempt wrote, for its release
    // The host pool's reservation for this attempt's working set (pixels,
    // latents, text rows, state): taken by preparation before it allocates,
    // given back when the attempt's files are released.
    std::shared_ptr<void> host_funding;
    TrainState state;
    std::vector<double> segment_step_ms;
};

// The LoRAs a run has saved (TrainRun::saved), kept as a small file in the
// job's directory beside its state: written whole after every save, read
// when the run is continued from that state. An absent or unreadable file is
// an empty list.
void write_train_saved(const std::string& job_id, const std::vector<TrainRun::Saved>& saved);
std::vector<TrainRun::Saved> read_train_saved(const std::string& job_id);
// The list is dropped with the state it stands beside: when that state is not
// gone on from (it is another request's, or older than where the run had got
// to elsewhere), what it lists is not this run's line any more.
void forget_train_saved(const std::string& job_id);

class TrainJob final : public GenerateJob {
public:
    // `resume_step` is the committed step of the state named by
    // params.resume_job (read at claim time), 0 for a fresh run.
    TrainJob(JobId id, TrainParams params, std::shared_ptr<const TrainDataset> dataset,
             std::int64_t resume_step = 0);

    const TrainParams& train() const { return train_; }
    const std::shared_ptr<TrainRun>& run() const { return run_; }

    std::vector<std::shared_ptr<Stage>> decompose(const StageDecomposerCtx& ctx) override;

    // Steps per segment for this job, fixed at construction so the stage graph
    // and every later plan agree.
    int segment_steps() const { return segment_steps_; }
    std::int64_t resume_step() const { return resume_step_; }

private:
    TrainParams train_;
    std::shared_ptr<TrainRun> run_;
    int segment_steps_ = 0;
    std::int64_t resume_step_ = 0;
};

// The clean base request a training job prepares and plans its frozen model with.
GenerateParams train_base_request(const TrainParams& params);

struct TrainingTuning {
    int segment_steps = 200;               // steps per segment before any step time is known
    int segment_target_seconds = 300;
    int commit_seconds = 60;               // a segment commits its state this often as it runs
    bool kernel_selftest = false;          // diagnostic: [train-kernel-selftest] before the first segment
    std::size_t dataset_max_bytes = 4ULL << 30;
    int max_images = 1000;
    int retention_hours = 72;              // unreleased datasets and job files are swept after this
    bool cuda_graph = true;                // offer the captured-step alternatives ([training] cuda_graph)
    int cuda_graph_shapes = 3;             // batch shapes of a segment that get a graph
    std::size_t cuda_graph_unmeasured_bytes = 128ULL << 20;   // driver memory set aside for an unmeasured graph
    int cuda_graph_lifetime = 256;         // step graphs a card builds before it stops offering them
    // Diagnostic: offer one segment alternative only -- "whole", "checkpoint",
    // "checkpoint2", "checkpoint4" or "checkpoint3of4", optionally "+graph"
    // -- so it can be measured. Empty: all.
    std::string plan_only;
    bool pool_trace = false;               // diagnostic: [train-pool] block-size histograms, plan and stage
    bool optimizer_kernel = true;          // the fused optimizer update on a card ([training] optimizer_kernel)
    bool step_digest = false;              // diagnostic: [train-step-digest] of every step's tensors
    // Diagnostic ([training] kernel_check): this many backward-kernel calls at
    // the start of EVERY training job are compared with autograd (it was the
    // first calls after the daemon started, so only the first job was ever
    // checked). A step's loss kernel comes after its model's kernels: the
    // count has to cover a whole step to reach it.
    int kernel_check = 0;
};
TrainingTuning& training_tuning();

// Step time last observed on this burrow for a kind of step (family, batch,
// resolution), 0 when none has run yet. The next job of that kind cuts its
// segments to [training] segment_target_seconds from it; until then
// segment_steps applies.
void note_train_step_ms(const TrainParams& params, double ms_per_step);
double observed_train_step_ms(const TrainParams& params);

// The plans a training stage may use on `card`, from those it offers: only
// the ones that fit the card beside its tagger, unless none does and one fits
// the card whole, in which case the card's tagger is withheld for the job and
// every plan stays (train_stages.cpp, "THE TAGGER COMES FIRST"). Called for
// every training stage by Stage::resource_plans_for_inputs.
std::vector<StageResourcePlan> training_plans_beside_tagger(const Stage& stage, const Gpu& card,
                                                            std::vector<StageResourcePlan> plans);

// Whether this thread is replaying a training stage's plan AHEAD of the
// stage's turn (SchedulerDriver::plan_worker sets it around such a replay).
// A replay made ahead decides nothing that lasts: the one lasting decision a
// training stage's planning makes (that its card's tagger is withheld for the
// job) is left to the stage's own replay, in its turn.
void set_ahead_plan_replay(bool ahead);
bool ahead_plan_replay();

// The caption text of every cached variant of one image, and which section of
// an Anima caption a tag belongs in (train_dataset.cpp).
std::vector<std::string> train_caption_variants(const TrainParams& params, const TrainImage& image,
                                                std::uint64_t image_index);
int caption_section(const std::string& tag);

}  // namespace foxburrow
