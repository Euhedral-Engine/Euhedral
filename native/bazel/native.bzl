"""The native product of one platform: the tree `cargo xtask native` writes to `build/native/<id>`."""

def _native_product_impl(ctx):
    tree = ctx.actions.declare_directory(ctx.attr.product)
    archives = ctx.files.archives
    zig = ctx.file.zig
    ctx.actions.run(
        executable = ctx.executable.xtask,
        arguments = [
            "native-pinned",
            "--product",
            ctx.attr.product,
            "--source",
            ".",
            "--archives",
            archives[0].dirname,
            "--work",
            tree.path + ".work",
            "--prefix",
            tree.path,
        ],
        inputs = depset(archives + ctx.files.sources),
        tools = [ctx.attr.zig_files[DefaultInfo].files],
        outputs = [tree],
        env = {"ZIG": zig.path},
        mnemonic = "NativeProduct",
        progress_message = "Building the native product " + ctx.attr.product,
    )
    return [DefaultInfo(files = depset([tree]), runfiles = ctx.runfiles(files = [tree]))]

native_product = rule(
    implementation = _native_product_impl,
    attrs = {
        "product": attr.string(mandatory = True, doc = "The id of the product in native-products.json."),
        "archives": attr.label(mandatory = True, allow_files = True, doc = "The pinned CUDA archives of the platform."),
        "sources": attr.label(mandatory = True, allow_files = True, doc = "What the build reads under native/."),
        "zig": attr.label(mandatory = True, allow_single_file = True, doc = "The Zig compiler."),
        "zig_files": attr.label(mandatory = True, doc = "Everything the Zig compiler needs to run."),
        "xtask": attr.label(
            default = "//rust/xtask:xtask",
            executable = True,
            cfg = "exec",
        ),
    },
    doc = "Builds a native product with `xtask native-pinned` from pinned archives.",
)
