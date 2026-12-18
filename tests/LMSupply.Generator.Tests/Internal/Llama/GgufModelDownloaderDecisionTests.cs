using AwesomeAssertions;
using LMSupply.Core.Download;
using LMSupply.Generator.Gguf;

namespace LMSupply.Generator.Tests.Internal.Llama;

/// <summary>
/// Tests for GgufModelDownloader.DecideRegistryFile — the pure, HW/network-free decision that picks
/// which GGUF quantization file to download for a registry model given a memory budget.
/// Capable budgets keep the registry default quant; tight budgets downscale to a smaller quant;
/// when nothing fits, the smallest is returned with a fallback signal. HW-free: budget + groups injected.
/// </summary>
public class GgufModelDownloaderDecisionTests
{
    private const long GB = 1024L * 1024 * 1024;

    private static GgufModelInfo Model() => new()
    {
        RepoId = "test/Model-GGUF",
        DisplayName = "Test Model",
        DefaultFile = "Model-Q4_K_M.gguf",
        ChatFormat = "chatml",
        ContextLength = 4096,
        License = LicenseTier.MIT,
        QuantizationType = "Q4_K_M",
    };

    private static GgufFileGroup Grp(string name, double gb) =>
        new() { PrimaryFileName = name, Parts = [name], TotalSizeBytes = (long)(gb * GB) };

    // Q4 5.0GB, Q3 3.5GB, Q2 2.5GB — distinct quant tiers of the same model.
    private static IReadOnlyList<GgufFileGroup> Groups() =>
    [
        Grp("Model-Q4_K_M.gguf", 5.0),
        Grp("Model-Q3_K_M.gguf", 3.5),
        Grp("Model-Q2_K.gguf", 2.5),
    ];

    [Fact]
    public void DefaultFits_AmpleRam_KeepsDefaultQuant()
    {
        // 32GB RAM (usable 28GB) holds Q4 (~7.5GB total incl. KV) → keep the registry default.
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 32 * GB);
        var d = GgufModelDownloader.DecideRegistryFile(Model(), Groups(), budget, vramOnly: false);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.DefaultFits);
        d.FileName.Should().Be("Model-Q4_K_M.gguf");
    }

    [Fact]
    public void Downscaled_DefaultTooBig_PicksLargestSmallerQuantThatFits()
    {
        // 10GB RAM (usable 6GB): Q4 (~7.5GB) does NOT fit, Q3 (~5.2GB) fits → downscale to Q3.
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 10 * GB);
        var d = GgufModelDownloader.DecideRegistryFile(Model(), Groups(), budget, vramOnly: false);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.Downscaled);
        d.FileName.Should().Be("Model-Q3_K_M.gguf");
    }

    [Fact]
    public void FallbackSmallest_NothingFits_ReturnsSmallestQuant()
    {
        // 7GB RAM (usable 3GB): even Q2 (~4GB total) does not fit → smallest as best-effort.
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 7 * GB);
        var d = GgufModelDownloader.DecideRegistryFile(Model(), Groups(), budget, vramOnly: false);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.FallbackSmallest);
        d.FileName.Should().Be("Model-Q2_K.gguf");
    }

    [Fact]
    public void GroupsUnavailable_FallsBackToRegistryDefaultFile()
    {
        // Repo listing failed (empty) → degrade to the registry default file rather than fail.
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 32 * GB);
        var d = GgufModelDownloader.DecideRegistryFile(Model(), [], budget, vramOnly: false);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.GroupsUnavailable);
        d.FileName.Should().Be("Model-Q4_K_M.gguf");
    }

    [Fact]
    public void VramOnly_LargeVram_KeepsDefaultViaVramBudget()
    {
        // GPU host: 24GB VRAM (usable 22GB) holds Q4 → keep default via VRAM budget.
        var budget = new AvailableMemory(VramBytes: 24 * GB, RamBytes: 4 * GB);
        var d = GgufModelDownloader.DecideRegistryFile(Model(), Groups(), budget, vramOnly: true);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.DefaultFits);
        d.FileName.Should().Be("Model-Q4_K_M.gguf");
    }

    // ─── BuildSelectionBudget: backend-aware budget (D2 integrated-GPU consistency) ───

    [Fact]
    public void BuildSelectionBudget_CpuBackend_ZeroesVram_UsesRam()
    {
        // Integrated GPU reports a (useless) 128MB VRAM; on a CPU backend it must be ignored.
        var gpu = new LMSupply.Runtime.GpuInfo
        {
            Vendor = LMSupply.Runtime.GpuVendor.Intel,
            TotalMemoryBytes = 128L * 1024 * 1024,
        };
        var budget = GgufModelDownloader.BuildSelectionBudget(
            cpuBackend: true, gpu, systemRamBytes: 16 * GB, contextLength: 4096, out var vramOnly);

        vramOnly.Should().BeFalse();
        budget.VramBytes.Should().Be(0, "CPU backend must not use the integrated-GPU VRAM reading");
        budget.RamBytes.Should().Be(16 * GB);
    }

    [Fact]
    public void BuildSelectionBudget_GpuBackend_UsesVram()
    {
        var gpu = new LMSupply.Runtime.GpuInfo
        {
            Vendor = LMSupply.Runtime.GpuVendor.Nvidia,
            TotalMemoryBytes = 24 * GB,
            FreeMemoryBytes = 22 * GB,
        };
        var budget = GgufModelDownloader.BuildSelectionBudget(
            cpuBackend: false, gpu, systemRamBytes: 32 * GB, contextLength: 4096, out var vramOnly);

        vramOnly.Should().BeTrue();
        budget.VramBytes.Should().Be(gpu.EffectiveAvailableBytes!.Value);
        budget.RamBytes.Should().Be(32 * GB);
    }

    // ─── SelectionBudgetFor — the file is chosen for the host, not for the memory free right now ───
    // 8 GB laptop GPU; one process loaded the 9B IQ4_XS at a 14336-token context and holds the GPU. A second
    // process on the same host must name the same file (and its status read must agree with its load).

    [Fact]
    public void SelectionBudgetFor_ABusyGpu_ChoosesTheSameFileAsAnIdleOne()
    {
        LMSupply.Runtime.GpuInfo Gpu(long freeBytes) => new()
        {
            Vendor = LMSupply.Runtime.GpuVendor.Nvidia,
            DeviceName = "8 GB laptop GPU",
            TotalMemoryBytes = 8 * GB,
            FreeMemoryBytes = freeBytes,
        };
        var model = Model() with { DefaultFile = Q4KS.PrimaryFileName, EstimatedSizeBytes = Q4KS.TotalSizeBytes };
        IReadOnlyList<GgufFileGroup> listing = [Q4KS, Q40, IQ4XS];

        var idle = GgufModelDownloader.SelectionBudgetFor(
            ExecutionProvider.Auto, Gpu(8 * GB - 300 * MiB), 32 * GB, 14336, out var idleVramOnly);
        var busy = GgufModelDownloader.SelectionBudgetFor(
            ExecutionProvider.Auto, Gpu(1300 * MiB), 32 * GB, 14336, out var busyVramOnly);

        busy.Should().Be(idle);
        busyVramOnly.Should().Be(idleVramOnly).And.BeTrue(
            "a busy GPU must not turn the file choice into a CPU, RAM-driven one");
        GgufModelDownloader.DecideRegistryFile(model, listing, busy, busyVramOnly)
            .Should().Be(GgufModelDownloader.DecideRegistryFile(model, listing, idle, idleVramOnly));
    }

    // ─── PlanFromCachedGroups — what a load settles on from the cache alone ───
    // Two aliases can share one repository and differ only in the file (gemma4-e4b Q4_0,
    // gemma4-e4b-q8_0 Q8_0). A cache holding only the smaller file must not turn the larger alias
    // into the smaller one on a host where the larger one fits.

    private static GgufModelInfo ModelWithEstimate(long? estimatedBytes) => Model() with { EstimatedSizeBytes = estimatedBytes };

    [Fact]
    public void PlanFromCache_DefaultFitsButOnlyAnotherQuantIsCached_IsUnsettled()
    {
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 32 * GB);
        var model = ModelWithEstimate((long)(5.0 * GB));

        // Before: DecideRegistryFile over the cached groups alone says Downscaled → Q2 was loaded.
        GgufModelDownloader.DecideRegistryFile(model, [Grp("Model-Q2_K.gguf", 2.5)], budget, vramOnly: false)
            .Reason.Should().Be(GgufModelDownloader.RegistryFileReason.Downscaled);

        GgufModelDownloader.PlanFromCachedGroups(model, [Grp("Model-Q2_K.gguf", 2.5)], budget, vramOnly: false)
            .Should().BeNull("the default fits this host, so the load fetches it rather than use another alias's file");
    }

    [Fact]
    public void PlanFromCache_DefaultDoesNotFit_CachedSmallerQuantStandsIn()
    {
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 10 * GB);
        var model = ModelWithEstimate((long)(5.0 * GB));

        GgufModelDownloader.PlanFromCachedGroups(model, [Grp("Model-Q2_K.gguf", 2.5)], budget, vramOnly: false)
            .Should().Be("Model-Q2_K.gguf", "the load would downscale anyway, and the cached quant fits");
    }

    [Fact]
    public void PlanFromCache_DefaultCachedAndFits_IsTheDefault()
    {
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 32 * GB);

        GgufModelDownloader.PlanFromCachedGroups(ModelWithEstimate((long)(5.0 * GB)), Groups(), budget, vramOnly: false)
            .Should().Be("Model-Q4_K_M.gguf");
    }

    [Fact]
    public void PlanFromCache_NothingCached_IsUnsettled()
    {
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 32 * GB);

        GgufModelDownloader.PlanFromCachedGroups(ModelWithEstimate((long)(5.0 * GB)), [], budget, vramOnly: false)
            .Should().BeNull();
    }

    [Fact]
    public void PlanFromCache_NoSizeEstimate_KeepsTheCachedDownscale()
    {
        // Without an estimate the default is not known to fit: the cached quant stands in, as before.
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 32 * GB);

        GgufModelDownloader.PlanFromCachedGroups(ModelWithEstimate(null), [Grp("Model-Q2_K.gguf", 2.5)], budget, vramOnly: false)
            .Should().Be("Model-Q2_K.gguf");
    }

    // ─── PlanRegistryFile — when the cache alone does not settle it, the listing does ───

    [Fact]
    public void PlanRegistryFile_NothingFits_CachedFileIsTheListingsSmallest_IsThatFile()
    {
        // An 8 GB GPU and a model whose every quantization is too big: the load lists the repository
        // and takes its smallest file. When that is the cached one, nothing is downloaded.
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 4 * GB);
        var model = ModelWithEstimate((long)(5.0 * GB));

        GgufModelDownloader.PlanFromCachedGroups(model, [Grp("Model-Q3_K_M.gguf", 3.5)], budget, vramOnly: false)
            .Should().BeNull("the cached file does not fit, so the cache alone cannot say what the load picks");

        GgufModelDownloader.PlanRegistryFile(model, [Grp("Model-Q3_K_M.gguf", 3.5)],
                [Grp("Model-Q4_K_M.gguf", 5.0), Grp("Model-Q3_K_M.gguf", 3.5)], budget, vramOnly: false)
            .Should().Be("Model-Q3_K_M.gguf");
    }

    [Fact]
    public void PlanRegistryFile_ListingHasASmallerUncachedFile_IsThatFile()
    {
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 4 * GB);
        var model = ModelWithEstimate((long)(5.0 * GB));

        GgufModelDownloader.PlanRegistryFile(model, [Grp("Model-Q3_K_M.gguf", 3.5)], Groups(), budget, vramOnly: false)
            .Should().Be("Model-Q2_K.gguf", "the load would fetch the smaller file, so the cached one is not what it opens");
    }

    [Fact]
    public void PlanRegistryFile_NoListing_IsUnsettled()
    {
        var budget = new AvailableMemory(VramBytes: 0, RamBytes: 4 * GB);

        GgufModelDownloader.PlanRegistryFile(ModelWithEstimate((long)(5.0 * GB)), [Grp("Model-Q3_K_M.gguf", 3.5)], null, budget, vramOnly: false)
            .Should().BeNull();
    }

    // ─── CachedWithinEstimate — a cached quantization the estimate cannot tell from the chosen one ───

    // unsloth/Qwen3.5-9B-GGUF: three quantizations within 5% of each other.
    private static GgufFileGroup Bytes(string name, long bytes) => new() { PrimaryFileName = name, Parts = [name], TotalSizeBytes = bytes };
    private static readonly GgufFileGroup Q4KS = Bytes("Qwen3.5-9B-Q4_K_S.gguf", 5_394_097_376);
    private static readonly GgufFileGroup Q40 = Bytes("Qwen3.5-9B-Q4_0.gguf", 5_379_417_312);
    private static readonly GgufFileGroup IQ4XS = Bytes("Qwen3.5-9B-IQ4_XS.gguf", 5_168_653_536);

    private static GgufModelDownloader.RegistryFileDecision Downscaled(GgufFileGroup g)
        => new(g.PrimaryFileName, GgufModelDownloader.RegistryFileReason.Downscaled);

    [Theory]
    [InlineData("Qwen3.5-9B-Q4_0.gguf")]
    [InlineData("Qwen3.5-9B-IQ4_XS.gguf")]
    public void CachedWithinEstimate_ALongerContextDownscalesToANearSizeFile_KeepsTheCachedOne(string chosen)
    {
        // A longer context moved the downscale from the cached Q4_K_S to a file 0.3% or 4% smaller.
        var listed = new[] { Q4KS, Q40, IQ4XS };

        GgufModelDownloader.CachedWithinEstimate([Q4KS], listed, Downscaled(listed.Single(g => g.PrimaryFileName == chosen)))
            .Should().Be(Q4KS.PrimaryFileName);
    }

    [Fact]
    public void CachedWithinEstimate_CachedFileIsFarLarger_Downloads()
    {
        // 3.5 GB cached against a 2.5 GB pick is 40% more than the estimate allowed for.
        GgufModelDownloader.CachedWithinEstimate([Grp("Model-Q3_K_M.gguf", 3.5)], Groups(), Downscaled(Grp("Model-Q2_K.gguf", 2.5)))
            .Should().BeNull();
    }

    [Fact]
    public void CachedWithinEstimate_CachedFileIsFarSmaller_Downloads()
    {
        // The budget fits a better file than the cached one; the download is a real gain.
        GgufModelDownloader.CachedWithinEstimate([Grp("Model-Q2_K.gguf", 2.5)], Groups(), Downscaled(Grp("Model-Q3_K_M.gguf", 3.5)))
            .Should().BeNull();
    }

    [Fact]
    public void CachedWithinEstimate_TheDefaultFits_IsNotReplaced()
    {
        // A default that fits is the alias's own file; a near-size cached file may be another alias's.
        var decision = new GgufModelDownloader.RegistryFileDecision(Q4KS.PrimaryFileName, GgufModelDownloader.RegistryFileReason.DefaultFits);

        GgufModelDownloader.CachedWithinEstimate([Q40], [Q4KS, Q40], decision).Should().BeNull();
    }

    [Fact]
    public void CachedWithinEstimate_SeveralNearFiles_KeepsTheLargest()
        => GgufModelDownloader.CachedWithinEstimate([IQ4XS, Q4KS], [Q4KS, Q40, IQ4XS], Downscaled(Q40))
            .Should().Be(Q4KS.PrimaryFileName);

    [Fact]
    public void PlanRegistryFile_NearSizeCachedFile_IsWhatTheLoadOpens()
    {
        // The read-only plan (IsModelDownloadedAsync, GetRemainingDownloadAsync) and the load agree.
        // Setup: the smallest budget on which the listing's pick is Q3_K_M (3.5 GB) — the cached Q3_K_L
        // (3.7 GB, 6% larger) is just over it, so the listing alone would download Q3_K_M.
        var model = Model();
        var cached = Grp("Model-Q3_K_L.gguf", 3.7);
        IReadOnlyList<GgufFileGroup> listed = [.. Groups(), cached];
        var budget = Enumerable.Range(0, 400)
            .Select(i => new AvailableMemory(VramBytes: 0, RamBytes: 4 * GB + i * 16 * 1024L * 1024))
            .First(b => GgufModelDownloader.DecideRegistryFile(model, listed, b, vramOnly: false).FileName == "Model-Q3_K_M.gguf");

        GgufModelDownloader.PlanRegistryFile(model, [cached], listed, budget, vramOnly: false)
            .Should().Be("Model-Q3_K_L.gguf");
    }

    // ---- Registry KV layout (sizes the cache like the server) ----

    private const long MiB = 1024L * 1024;

    // bartowski/Qwen2.5-7B-Instruct-GGUF: the registry default and the next smaller quantization.
    private static IReadOnlyList<GgufFileGroup> Qwen25Groups() =>
    [
        new() { PrimaryFileName = "Qwen2.5-7B-Instruct-Q4_K_M.gguf", Parts = ["Qwen2.5-7B-Instruct-Q4_K_M.gguf"], TotalSizeBytes = 4_683_073_984 },
        new() { PrimaryFileName = "Qwen2.5-7B-Instruct-IQ4_XS.gguf", Parts = ["Qwen2.5-7B-Instruct-IQ4_XS.gguf"], TotalSizeBytes = 4_218_473_152 },
    ];

    // An 8 GB laptop GPU with 7,957 MB free, sized for the default budget context.
    private static AvailableMemory EightGbGpu() => new(VramBytes: 7_957 * MiB, RamBytes: 32 * GB, GgufModelRegistry.DefaultBudgetContextLength);

    [Fact]
    public void RegistryKvLayout_KeepsTheDefaultQuantThatFits()
    {
        var qwen = GgufModelRegistry.Resolve("gguf:qwen2.5-7b")!;

        var d = GgufModelDownloader.DecideRegistryFile(qwen, Qwen25Groups(), EightGbGpu(), vramOnly: true);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.DefaultFits,
            "4.7 GB of weights and a 224 MB cache (4 KV heads, 4,096 tokens) fit the 8 GB GPU");
        d.FileName.Should().Be("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
    }

    [Fact]
    public void WithoutAKvLayout_TheFileSizeEstimateDownscales()
    {
        // The file-size estimate sizes this model's cache at 1.3 GB — the downscale a consumer measured (IQ4_XS).
        var qwen = GgufModelRegistry.Resolve("gguf:qwen2.5-7b")! with { KvCacheBytesPerToken = null };

        var d = GgufModelDownloader.DecideRegistryFile(qwen, Qwen25Groups(), EightGbGpu(), vramOnly: true);

        d.Reason.Should().Be(GgufModelDownloader.RegistryFileReason.Downscaled);
        d.FileName.Should().Be("Qwen2.5-7B-Instruct-IQ4_XS.gguf");
    }
}
