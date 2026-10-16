#pragma once

// The OpenAI-shaped LLM endpoint, /api/v1/llm/* (LLM_DESIGN §4.2):
//   GET  /api/v1/llm/models
//   POST /api/v1/llm/tokenize
//   POST /api/v1/llm/chat/completions   (streaming SSE and non-streaming)
//
// Authentication is [llm] api_key only, from the Authorization header only
// (never the URL), compared in constant time; the burrow's ordinary api_token
// does not open these routes.

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/http.hpp>

#include <cstdint>
#include <string_view>

namespace foxburrow {

// True for a request target this module serves.
bool is_llm_target(std::string_view target);

// Serves one request whose header has been read. Returns false when the
// connection must be closed afterwards.
bool handle_llm_request(boost::asio::ip::tcp::socket& socket, boost::beast::flat_buffer& buffer,
                        boost::beast::http::request_parser<boost::beast::http::empty_body>&& header,
                        std::uint64_t conn_id);

}  // namespace foxburrow
