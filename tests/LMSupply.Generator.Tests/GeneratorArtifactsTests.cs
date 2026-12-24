using LMSupply.Lifecycle;
using AwesomeAssertions;
using LMSupply.Generator.Gguf;
using LMSupply.Llama.Server;
using Xunit;

namespace LMSupply.Generator.Tests;

/// <summary>
/// <see cref="GeneratorArtifacts"/>: a GGUF model is available offline only when its weights and the llama-server it runs on
/// are both cached; an ONNX model needs no server; delete by alias removes the repository the alias names and never a local
/// path. Network-free — local model files, a seeded hub cache and a private llama-server cache.
/// </summary>
public sealed class GeneratorArtifactsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "lmsupply-genartifacts-" + Guid.NewGuid().ToString("N"));
    private readonly string _serverCache;
    private readonly string _ggufFile;

    public GeneratorArtifactsTests()
    {
        _serverCache = Path.Combine(_dir, "llama-server");
        Directory.CreateDirectory(_serverCache);
        _ggufFile = Path.Combine(_dir, "tiny-model.Q4_K_M.gguf");
        File.WriteAllBytes(_ggufFile, "GGUF"u8.ToArray());
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort temp cleanup */ }
        GC.SuppressFinalize(this);
    }

    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private GeneratorArtifacts Artifacts() => new(new GeneratorOptions
    {
        Provider = ExecutionProvider.Cpu,
        CacheDirectory = Path.Combine(_dir, "hub"),
        // No background update check: these tests must not reach the network.
        ServerUpdateOptions = new LlamaServerUpdateOptions { CacheDirectory = _serverCache, AutoDownloadUpdates = false },
    });

    private void SeedServer()
    {
        var versionDir = Path.Combine(_serverCache, "b9898", "cpu");
        Directory.CreateDirectory(versionDir);
        File.WriteAllBytes(Path.Combine(versionDir, OperatingSystem.IsWindows() ? "llama-server.exe" : "llama-server"), "binary"u8.ToArray());
    }

    [Fact]
    public async Task AGgufModelWithoutAServer_IsNotAvailableOffline_AndWithOneItIs()
    {
        var artifacts = Artifacts();
        (await artifacts.IsAvailableOfflineAsync(_ggufFile, Ct)).Should().BeFalse("a load with downloads disabled would find no llama-server");

        SeedServer();

        (await artifacts.IsAvailableOfflineAsync(_ggufFile, Ct)).Should().BeTrue();
    }

    [Fact]
    public async Task AnOnnxModelDirectory_NeedsNoServer_ButItsBackendsRuntime()
    {
        var onnxDir = Path.Combine(_dir, "onnx-model");
        Directory.CreateDirectory(onnxDir);
        OnnxGeneratorBackendRegistry.ResetForTests();
        try
        {
            (await Artifacts().IsAvailableOfflineAsync(onnxDir, Ct)).Should().BeFalse("without the ONNX backend a load fails");
            (await Artifacts().GetRemainingDownloadAsync(onnxDir, Ct)).RuntimeBytes.Should().BeNull();

            OnnxGeneratorBackendRegistry.Register(new RuntimeOnlyBackend(cached: true));
            (await Artifacts().IsAvailableOfflineAsync(onnxDir, Ct)).Should().BeTrue("no server is needed, only the backend's runtime");
            (await Artifacts().GetRemainingDownloadAsync(onnxDir, Ct)).Should().Be(new RemainingDownload(0, 0));

            OnnxGeneratorBackendRegistry.ResetForTests();
            OnnxGeneratorBackendRegistry.Register(new RuntimeOnlyBackend(cached: false));
            (await Artifacts().IsAvailableOfflineAsync(onnxDir, Ct)).Should().BeFalse();
            (await Artifacts().GetRemainingDownloadAsync(onnxDir, Ct)).RuntimeBytes.Should().Be(RuntimeOnlyBackend.Bytes);
        }
        finally
        {
            OnnxGeneratorBackendRegistry.ResetForTests();
        }
    }

    // An ONNX backend that only answers about its runtime: cached, or a fixed size still to download
    private sealed class RuntimeOnlyBackend(bool cached) : Abstractions.IOnnxGeneratorBackend
    {
        public const long Bytes = 300_000_000;

        public Abstractions.IGeneratorModel CreateModel(string modelId, string modelPath, Abstractions.IChatFormatter chatFormatter, GeneratorOptions options, string? configBasePath = null)
            => throw new NotSupportedException();

        public Abstractions.IOnnxGeneratorModelFactory CreateFactory(string cacheDirectory, ExecutionProvider provider) => throw new NotSupportedException();

        public Task EnsureRuntimeAsync(ExecutionProvider provider, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken) => throw new NotSupportedException();

        public Task<bool> IsRuntimeAvailableOfflineAsync(ExecutionProvider provider, CancellationToken cancellationToken) => Task.FromResult(cached);

        public Task<long?> GetRuntimeDownloadBytesAsync(ExecutionProvider provider, CancellationToken cancellationToken) => Task.FromResult<long?>(cached ? 0 : Bytes);

        public Task DownloadRuntimeAsync(ExecutionProvider provider, IProgress<DownloadProgress>? progress, CancellationToken cancellationToken) => Task.CompletedTask;
    }

    [Fact]
    public async Task AModelThatIsNotThere_IsNotAvailableOffline()
    {
        SeedServer();

        (await Artifacts().IsAvailableOfflineAsync(Path.Combine(_dir, "missing.gguf"), Ct)).Should().BeFalse();
    }

    [Fact]
    public async Task Download_OfALocalGgufModel_WithTheServerCached_LeavesItAvailableOffline()
    {
        SeedServer();
        var artifacts = Artifacts();

        await artifacts.DownloadAsync(_ggufFile, cancellationToken: Ct);

        (await artifacts.IsAvailableOfflineAsync(_ggufFile, Ct)).Should().BeTrue();
        artifacts.Kind.Should().Be("generator");
    }

    // A snapshot named after a branch is this library's own (CacheManager.IsOwnSnapshotDirectory), so a delete removes it.
    private void SeedHubGguf(string repoId, string file)
    {
        var snapshot = Path.Combine(_dir, "hub", "models--" + repoId.Replace("/", "--"), "snapshots", "main");
        Directory.CreateDirectory(snapshot);
        File.WriteAllBytes(Path.Combine(snapshot, file), "GGUF"u8.ToArray());
    }

    [Fact]
    public async Task Delete_ByAGgufAlias_ThatAloneUsesItsRepository_RemovesTheRepository()
    {
        SeedServer();
        var artifacts = Artifacts();
        var info = GgufModelRegistry.Resolve("gguf:gemma4-e2b", ExecutionProvider.Cpu)!;
        SeedHubGguf(info.RepoId, info.DefaultFile);
        (await LocalGenerator.IsModelDownloadedAsync("gguf:gemma4-e2b", new GeneratorOptions { Provider = ExecutionProvider.Cpu, CacheDirectory = Path.Combine(_dir, "hub") }, cancellationToken: TestContext.Current.CancellationToken))
            .Should().BeTrue("the seed is what a load of the alias opens");

        artifacts.Delete("gguf:gemma4-e2b").Should().BeTrue();

        (await artifacts.IsAvailableOfflineAsync("gguf:gemma4-e2b", Ct)).Should().BeFalse();
        Directory.Exists(Path.Combine(_dir, "hub", "models--" + info.RepoId.Replace("/", "--"))).Should().BeFalse();
        artifacts.Delete("gguf:gemma4-e2b").Should().BeFalse("nothing is left");
    }

    [Fact]
    public async Task Delete_OfOneOfTwoAliasesSharingARepository_DeletesWhatThatAliasLoads_AndKeepsTheOther()
    {
        // gguf:gemma4-e4b (Q4_0) and gguf:gemma4-e4b-q8_0 (Q8_0) are two quantizations of one repository.
        var options = new GeneratorOptions { Provider = ExecutionProvider.Cpu, CacheDirectory = Path.Combine(_dir, "hub") };
        var first = GgufModelRegistry.Resolve("gguf:gemma4-e4b", ExecutionProvider.Cpu)!;
        var second = GgufModelRegistry.Resolve("gguf:gemma4-e4b-q8_0", ExecutionProvider.Cpu)!;
        first.RepoId.Should().Be(second.RepoId);
        SeedHubGguf(first.RepoId, first.DefaultFile);
        SeedHubGguf(second.RepoId, second.DefaultFile);
        IReadOnlyList<string> Planned()
        {
            using var downloader = new GgufModelDownloader(options.CacheDirectory, localFilesOnly: true);
            return downloader.PlanRegistryFiles(first, options.SelectionProvider, options.MaxContextLength);
        }

        var planned = Planned();

        LocalGenerator.DeleteModel("gguf:gemma4-e4b", options).Should().Be(planned.Count > 0);

        // Exactly the files the alias loads on this host are gone (its default, or a smaller quantization when the default
        // would not fit this machine); every other file of the repository stays.
        var snapshot = Path.Combine(_dir, "hub", "models--" + first.RepoId.Replace("/", "--"), "snapshots", "main");
        foreach (var file in new[] { first.DefaultFile, second.DefaultFile })
            File.Exists(Path.Combine(snapshot, file)).Should().Be(!planned.Contains(file), file);
        (await LocalGenerator.IsModelDownloadedAsync("gguf:gemma4-e4b", options, cancellationToken: TestContext.Current.CancellationToken))
            .Should().Be(Planned().Count > 0, "a host too small for the default now loads the file that stayed; any other has none");
    }

    [Fact]
    public async Task Delete_ByARepositoryId_RemovesIt()
    {
        SeedServer();
        var artifacts = Artifacts();
        SeedHubGguf("example-org/tiny-GGUF", "tiny.Q4_K_M.gguf");
        (await artifacts.IsAvailableOfflineAsync("example-org/tiny-GGUF", Ct)).Should().BeTrue();

        artifacts.Delete("example-org/tiny-GGUF").Should().BeTrue();

        (await artifacts.IsAvailableOfflineAsync("example-org/tiny-GGUF", Ct)).Should().BeFalse();
    }

    [Fact]
    public void Delete_OfALocalPath_KeepsTheFile()
    {
        Artifacts().Delete(_ggufFile).Should().BeFalse();

        File.Exists(_ggufFile).Should().BeTrue("a local path is the caller's file, not the cache's");
    }
}
