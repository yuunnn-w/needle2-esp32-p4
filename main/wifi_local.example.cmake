# Copy this file to wifi_local.cmake to build a network into the firmware.
#
# wifi_local.cmake is not tracked by git: the credentials stay on the machine that
# builds the image, and nothing private is pushed. Without the file the firmware
# has no built-in network and waits for `!wifi <SSID> [PASSWORD]` on the serial
# console.
#
# NVS wins over these values, so `!wifi` can move a board to another network
# without rebuilding, and `!wifi clear` puts it back on what is compiled in.

set(NEEDLE_WIFI_SSID     "MyNetwork")
set(NEEDLE_WIFI_PASSWORD "my-password")

# A name with non-ASCII characters is fine: this file is UTF-8 and the bytes go
# to the Wi-Fi driver as they are. Only the serial console needs the `hex:`
# spelling, because terminals re-encode what you type there.
