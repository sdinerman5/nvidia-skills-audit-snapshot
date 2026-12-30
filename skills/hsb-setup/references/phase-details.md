<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

# Owner-run bring-up phases

Use the user guide shipped with the approved NVIDIA Holoscan Sensor Bridge release. The owner runs each setup phase and shares only relevant, sanitized outcomes. These phases describe an order of operations for review.

| Phase | Owner verifies | Evidence to share |
| --- | --- | --- |
| Identify the hardware | Confirm the device model, GPU mode, board port, cable, and supported OS release. | Device family and versions. |
| Resolve the dependency | Use the official NVIDIA Holoscan Sensor Bridge repository at a reviewed release or immutable commit. Confirm any required package and image identities before building. | Repository and release identifier, compatibility result. |
| Check host readiness | Compare the selected interface, route, MTU, and Docker access with the release guide. Separate read-only checks from maintenance that would change host state. | Interface role, link status, and checks passed or missing. |
| Prepare the demo | Use the matching build mode from [platform mapping](../docs/platform-mapping.md). Run the demo on the dedicated devkit using the least privileges the guide supports. | Build result and the first relevant failure if any. |
| Validate the bridge | Check control-plane reachability, enumerate the board, and compare the reported firmware with the approved release. | Pass/fail for each check and the reported firmware version. |
| Close the session | Stop the owner-launched demo, release the camera and port leases, and record remaining maintenance needs. | Confirmation of cleanup and any open issue. |

Use targeted approved changes for any additional maintenance. Preserve the existing Docker membership, firewall, active network routes, and firmware unless the device owner has reviewed a specific change. Registry authentication belongs only in the owner's approved credential store.
