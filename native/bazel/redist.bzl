"""The CUDA redistributable archives of one platform, as `native/native-products.json` pins them."""

def _cuda_redist_impl(repository_ctx):
    manifest_path = repository_ctx.path(Label("//:native/native-products.json"))
    repository_ctx.watch(manifest_path)
    manifest = json.decode(repository_ctx.read(manifest_path))
    components = manifest["redistributables"].get(repository_ctx.attr.platform)
    if components == None:
        fail("native/native-products.json lists no redistributables for " + repository_ctx.attr.platform)
    for name, component in components.items():
        file = component["path"].rsplit("/", 1)[-1]
        repository_ctx.download(
            url = manifest["downloadRoot"] + component["path"],
            output = "archives/" + file,
            sha256 = component["sha256"],
        )
    repository_ctx.file("archives/BUILD.bazel", """
filegroup(
    name = "archives",
    srcs = glob(["*.tar.xz", "*.zip"], allow_empty = True),
    visibility = ["//visibility:public"],
)
""")

cuda_redist = repository_rule(
    implementation = _cuda_redist_impl,
    attrs = {"platform": attr.string(mandatory = True)},
    doc = "Downloads the CUDA archives of `platform` into `archives/`, each checked against its pinned SHA-256.",
)
