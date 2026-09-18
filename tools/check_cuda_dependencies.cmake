if(NOT DEFINED NINJA OR NOT DEFINED BUILD_DIR)
    message(FATAL_ERROR "CUDA dependency audit requires the configured Ninja and build directory")
endif()

execute_process(COMMAND "${NINJA}" -C "${BUILD_DIR}" -t deps
    OUTPUT_VARIABLE dependencies ERROR_VARIABLE failure RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "Cannot inspect CUDA header dependencies: ${failure}")
endif()
string(REGEX MATCHALL "[^\n]*\\.cu\\.o: #deps 0[^\n]*" missing "${dependencies}")
if(missing)
    list(JOIN missing "\n" details)
    message(FATAL_ERROR
        "CUDA objects have no tracked header dependencies; refusing a potentially mixed ABI.\n"
        "Clean these object targets and rebuild before running the daemon:\n${details}")
endif()
