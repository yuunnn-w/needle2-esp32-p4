idf_component_register(SRCS "main.c" "net_server.c"
                       INCLUDE_DIRS "."
                       REQUIRES needle fatfs esp_driver_sdmmc sdmmc esp_psram esp_timer
                                esp_partition esp_driver_dma esp_app_format
                                esp_wifi esp_netif esp_event esp_http_server nvs_flash)

# The demo page the board serves at /. It lives in flash as bytes, so the page
# works with no internet and no build-time escaping step; the two symbols below
# are the start and one past the end of the file.
target_add_binary_data(${COMPONENT_LIB} "web/index.html" BINARY)

# A machine can keep its own network out of the repository: put it in
# main/wifi_local.cmake (not tracked - see wifi_local.example.cmake). CMake reads
# that file when it configures and generates wifi_local.h from wifi_local.h.in,
# so adding, changing or removing the network is a build-system dependency like
# any other header edit. Without the file the firmware has no built-in network:
# it waits for `!wifi <SSID> [PASSWORD]` on the serial console.
set(NEEDLE_WIFI_SSID     "")
set(NEEDLE_WIFI_PASSWORD "")
set(NEEDLE_WIFI_LOCAL "${CMAKE_CURRENT_SOURCE_DIR}/wifi_local.cmake")
if(NOT EXISTS "${NEEDLE_WIFI_LOCAL}")
    # Create it empty rather than leaving it absent: a file CMake has read is a
    # dependency it watches, so filling this one in later is noticed. It is not
    # tracked by git either way.
    file(WRITE "${NEEDLE_WIFI_LOCAL}"
         "# No network built into this machine. Copy wifi_local.example.cmake\n"
         "# here (same name, without the .example) to give the board one.\n")
endif()
include("${NEEDLE_WIFI_LOCAL}")
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/wifi_local.h.in"
               "${CMAKE_CURRENT_BINARY_DIR}/generated/wifi_local.h")

# Must match components/needle: bench_decode prints the per-phase counters.
# -Wshadow matches the engine component: the port declares a lot of names that
# collide with the ones around it (sessions, helpers, per-phase buffers), and a
# shadowed one is how a port bug hides in code that is otherwise warning-clean.
target_compile_options(${COMPONENT_LIB} PRIVATE -DND_PROFILE -Wshadow)
target_include_directories(${COMPONENT_LIB} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
