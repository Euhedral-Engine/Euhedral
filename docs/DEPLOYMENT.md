# Docker deployment

Run deployment from a clean, committed `main` checkout. Each invocation accepts one file, either host YAML or a
Docker-format env file.

```bash
mise deploy euhedral.yaml
# or
mise deploy .env
```

The task reads everything it needs from that file. It pulls `origin/main`, builds the Rust server's image
(`rust/Dockerfile`) from that commit,
mounts the model and configuration, and starts the service on `127.0.0.1` at the configured port. No separate
image build or mount arguments are needed. Mise manages the Python runner and YAML parser dependencies.
The host needs a compatible NVIDIA driver. Deploy checks for a Docker NVIDIA runtime or NVIDIA CDI devices;
when neither is available, it discovers the host driver libraries and mounts them with the GPU device nodes.
This also works with YAML, without additional configuration or NVIDIA Container Toolkit installation.

The default deployment profile is Qwen4 35B-A3B NVFP4 with FP8 KV and the public model ID
`qwen4-35b-a3b`. Supply the model artifact on the host.

## YAML configuration

Use [the example configuration](../config/euhedral.example.yaml). `model.artifact` is the model file's **host path**;
relative paths resolve from the YAML file's directory. For example:

```yaml
model:
  artifact: /path/to/qwen4-35b-a3b-nvfp4.edrl
  name: qwen4-35b-a3b
context:
  kv-cache-format: fp8
speculation:
  mode: none
memory:
  host-limit: 12GiB
  weight-streaming:
    qwen4-expert-routing: device-if-resident
server:
  port: 1738
```

Deploy mounts the YAML read-only at `/etc/euhedral/custom.yaml` and the model at `/models/model.edrl`, then
passes `--config /etc/euhedral/custom.yaml` to the server. It overrides the artifact path inside the container
without editing your YAML. `model.name` supplies the public model ID used to verify the deployment.
`server.port` selects the listening, published, and health-check port (default `1738`). All other engine settings
come from the mounted YAML. Environment variables set in the container can override YAML settings. The server
refuses unknown YAML keys and retired environment variables at startup.

The engine reads the model through io_uring, which Docker's default seccomp profile blocks, so deploy runs the
container with `--security-opt seccomp=unconfined`. Docker cannot add system calls to its default profile from the
command line, and a custom profile would have to carry a full copy of that profile. The host's
`kernel.io_uring_disabled` must be 0.

## Environment file

Copy [.env.example](../.env.example) to `.env` and fill it in. Set `EUHEDRAL_ARTIFACT_FILE` (or
`EUHEDRAL_MODEL_ARTIFACT`) to the host model path and `EUHEDRAL_MODEL_NAME` to the public model name.
Relative host paths resolve from the `.env` file's directory. `EUHEDRAL_SERVER_PORT` takes precedence over
`PORT`, defaulting to `1738`. `EUHEDRAL_HOST_CPUS` is optional; omit it to select workers automatically.

Deploy passes the file to Docker using its literal `KEY=VALUE` format; it never sources it as a shell script.
It mounts the model and sets the artifact path and health-check port inside the container automatically.

For a dense artifact such as Qwen3.8 or Swift, use its host path and public model ID. To keep automatic KV
selection, artifact-controlled speculation, and automatic host admission with the image configuration,
set these in the env file or pass them with `docker run -e`.

```dotenv
EUHEDRAL_CONTEXT_KV_CACHE_FORMAT=auto
EUHEDRAL_SPECULATION_MODE=artifact
EUHEDRAL_MEMORY_HOST_LIMIT=auto
```

With a custom YAML, use `context.kv-cache-format: auto`, `speculation.mode: artifact`, and
`memory.host-limit: auto`, or keep the values from your previous configuration.

To override automatic driver discovery, set both `EUHEDRAL_CUDA_DRIVER_FILE` and `EUHEDRAL_PTX_JIT_FILE`
in `.env`. Deploy mounts those libraries and passes the NVIDIA device nodes instead of using `--gpus all`.

## Cutover and rollback

When replacing a running deployment, use a separate candidate configuration file. Keep the previous artifact
and any YAML mounted by the running container unchanged at their original paths while that container is
the rollback target.

The existing service stays up while the image builds. Deploy switches the `euhedral-inference-serve` container
only after the build succeeds, then checks Docker health, `/health` (`200` with `"status":"up"` and
`"engine":"ready"`), `/v1/models`, and a chat completion that generates text.
It checks the candidate's public model ID against the configuration. If cutover fails, deploy restores the
previous container and checks Docker health, `/health`, `/v1/models`, and generation using the restored
service's advertised model ID. Keep the same published port during cutover so deploy can verify either service.

Deploy removes the old Euhedral containers and images after a successful cutover. Keep the previous artifact and
its YAML or env file. To serve that artifact again, run `mise deploy <previous-config>` from a clean `main`
checkout. This uses the current server build with the previous model settings. If the previous configuration
is a dense-model env file from before the Qwen4 defaults, use a copy that explicitly sets the
[KV, speculation, and host-limit overrides](#environment-file) shown above, or preserves the corresponding
values if they were already set.

The [operations guide](OPERATIONS.md) covers environment overrides, health checks, metrics, and shutdown.
