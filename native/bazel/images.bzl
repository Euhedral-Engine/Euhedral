"""The kernel images of a native product: one action per module, and a manifest that names them."""

load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")

# What one NVRTC compile asks of the machine, so Bazel starts only as many as fit: a process per module, one core each.
# The memory is the peak of the largest module (trellis_fp8, 0.47 GB) rounded up to 1 GB.
_COMPILE_MEMORY_MB = 1024

def _compile_resources(os, inputs):
    return {"cpu": 1, "memory": _COMPILE_MEMORY_MB}

def _kernel_images_impl(ctx):
    # What the compile reads of the product, as a tree of its own: a change to the C++ sources changes the product and
    # not this tree, so no image is compiled again for it.
    product = ctx.actions.declare_directory(ctx.label.name + "_inputs")
    ctx.actions.run_shell(
        command = """set -eu
mkdir -p "$2/cuda" "$2/lib"
cp -rL "$1/share" "$2/share"
cp -rL "$1/cuda/include" "$2/cuda/include"
cp -L "$1"/lib/libnvrtc* "$2/lib/"
""",
        arguments = [ctx.file.product.path, product.path],
        inputs = [ctx.file.product],
        outputs = [product],
        mnemonic = "KernelImageInputs",
        progress_message = "Collecting the kernel sources, the CUDA headers and NVRTC",
    )
    arch = ctx.attr._arch[BuildSettingInfo].value
    images = {}
    for root in ctx.attr.modules:
        image = ctx.actions.declare_file("images/%s.cubin" % root.replace("/", "_"))
        images[root] = image
        ctx.actions.run(
            executable = ctx.executable.tool,
            arguments = [
                "compile",
                "--product",
                product.path,
                "--arch",
                arch,
                "--compiler",
                ctx.attr.compiler,
                "--module",
                root,
                "--out",
                image.path,
            ],
            inputs = [product],
            outputs = [image],
            mnemonic = "KernelImage",
            resource_set = _compile_resources,
            progress_message = "Compiling the kernel module " + root,
        )
    manifest = ctx.outputs.manifest
    arguments = ["manifest", "--product", product.path, "--arch", arch, "--out", manifest.path]
    for root, image in images.items():
        arguments += ["--image", "%s=%s" % (root, image.path)]
    ctx.actions.run(
        executable = ctx.executable.tool,
        arguments = arguments,
        inputs = [product] + images.values(),
        outputs = [manifest],
        mnemonic = "KernelImageManifest",
        progress_message = "Writing the manifest of the kernel images",
    )
    files = depset([manifest] + images.values())
    return [DefaultInfo(files = files, runfiles = ctx.runfiles(transitive_files = files))]

kernel_images = rule(
    implementation = _kernel_images_impl,
    outputs = {"manifest": "images/manifest.txt"},
    attrs = {
        "product": attr.label(mandatory = True, allow_single_file = True, doc = "The native product tree the modules compile from."),
        "modules": attr.string_list(mandatory = True, doc = "The module roots of the catalog; the manifest step refuses a list that differs from it."),
        "compiler": attr.string(mandatory = True, doc = "The NVRTC version (<major>.<minor>) the product must bundle; the action fails on another."),
        "tool": attr.label(mandatory = True, executable = True, cfg = "exec"),
        "_arch": attr.label(default = "//native/bazel:device_arch"),
    },
    doc = "Compiles the kernel modules of a native product for the device architecture, as the loader would.",
)
