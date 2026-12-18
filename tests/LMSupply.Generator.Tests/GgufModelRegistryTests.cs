using AwesomeAssertions;
using LMSupply.Generator.Gguf;
using LMSupply.Runtime;
using Xunit;

namespace LMSupply.Generator.Tests;

public class GgufModelRegistryTests
{
    [Theory]
    [InlineData("gguf:gemma4-e4b")]
    [InlineData("gguf:gemma4-e2b")]
    [InlineData("gguf:gemma4-26b-a4b")]
    [InlineData("gguf:gemma4-e4b-q8_0")]
    [InlineData("gguf:gemma4-31b")]
    [InlineData("gguf:frontier")]
    [InlineData("gguf:entry")]
    [InlineData("gguf:basic")]
    [InlineData("gguf:balanced")]
    public void Resolve_WithPrefixedAlias_ReturnsModelInfo(string alias)
    {
        var result = GgufModelRegistry.Resolve(alias);

        result.Should().NotBeNull();
        result!.RepoId.Should().NotBeNullOrWhiteSpace();
        result.DefaultFile.Should().EndWith(".gguf");
        result.ChatFormat.Should().NotBeNullOrWhiteSpace();
    }

    [Theory]
    [InlineData("gemma4-e4b")]
    [InlineData("gemma4-e2b")]
    [InlineData("gemma4-26b-a4b")]
    [InlineData("entry")]
    [InlineData("balanced")]
    public void Resolve_WithoutPrefix_ReturnsModelInfo(string alias)
    {
        var result = GgufModelRegistry.Resolve(alias);

        result.Should().NotBeNull();
        result!.RepoId.Should().Contain("/");
    }

    [Theory]
    [InlineData("unknown-model")]
    [InlineData("nonexistent")]
    [InlineData("")]
    [InlineData(null)]
    public void Resolve_WithInvalidAlias_ReturnsNull(string? alias)
    {
        var result = GgufModelRegistry.Resolve(alias!);

        result.Should().BeNull();
    }

    /// <summary>
    /// Every registered GGUF alias records its KV cache layout, read from the file's attention metadata: the file choice
    /// before download sizes the cache from it (a count from the hidden size over-states grouped-query models several
    /// times over and downscaled Qwen2.5-7B from Q4_K_M to IQ4_XS on an 8 GB GPU).
    /// </summary>
    [Fact]
    public void EveryAlias_RecordsItsKvCacheLayout()
    {
        foreach (var alias in GgufModelRegistry.GetAliases())
        {
            var model = GgufModelRegistry.Resolve(alias)!;
            model.KvCacheBytesPerToken.Should().BeGreaterThan(0, because: $"{alias} must record its KV cache bytes per token");
        }
    }

    [Theory]
    [InlineData("gguf:qwen2.5-7b", 16_384, 896L * 1024 * 1024)]           // llama-server: 896.00 MiB
    [InlineData("gguf:entry", 16_384, 192L * 1024 * 1024)]           // llama-server: 192.00 MiB (6 of 24 layers)
    [InlineData("gguf:gemma4-e4b", 16_384, 256L * 1024 * 1024 + 41_943_040)] // 256 MiB + one sequence's window
    public void KvCacheEstimate_MatchesTheServer(string alias, int context, long expected)
        => GgufModelRegistry.Resolve(alias)!.EstimateKvCacheBytes(context).Should().Be(expected);

    [Fact]
    public void GetAllModels_ReturnsNonEmptyList()
    {
        var models = GgufModelRegistry.GetAllModels();

        models.Should().NotBeEmpty();
        models.Should().AllSatisfy(m =>
        {
            m.RepoId.Should().NotBeNullOrWhiteSpace();
            m.DefaultFile.Should().EndWith(".gguf");
            m.ContextLength.Should().BeGreaterThan(0);
        });
    }

    [Fact]
    public void DefaultModel_HasValidConfiguration()
    {
        var model = GgufModelRegistry.Resolve("gguf:gemma4-e4b");

        model.Should().NotBeNull();
        model!.RepoId.Should().Contain("gemma-4");
        model.ChatFormat.Should().Be("gemma4");
        model.DefaultFile.Should().Contain("Q4_0"); // no K-quant is published for this repo
        model.ContextLength.Should().BeGreaterThanOrEqualTo(4096);
    }

    [Fact]
    public void AllModels_HaveValidChatFormats()
    {
        var validFormats = new[] { "chatml", "gemma", "gemma4", "phi3" };
        var models = GgufModelRegistry.GetAllModels();

        models.Should().AllSatisfy(m =>
        {
            validFormats.Should().Contain(m.ChatFormat,
                $"Model {m.DisplayName} has unexpected chat format: {m.ChatFormat}");
        });
    }

    [Fact]
    public void GetAliases_ReturnsExpectedAliases()
    {
        var aliases = GgufModelRegistry.GetAliases();

        aliases.Should().Contain("gguf:gemma4-e4b");
        aliases.Should().Contain("gguf:gemma4-e2b");
        aliases.Should().Contain("gguf:gemma4-26b-a4b");
        aliases.Should().Contain("gguf:gemma4-e4b-q8_0");
        aliases.Should().Contain("gguf:gemma4-31b");
        aliases.Should().Contain("gguf:frontier");
        aliases.Should().Contain("gguf:entry");
        aliases.Should().Contain("gguf:basic");
        aliases.Should().Contain("gguf:balanced");
        aliases.Should().Contain("gguf:advanced");
        aliases.Should().Contain("gguf:qwen3.6-35b-a3b-q4_k_m");
    }

    [Fact]
    public void GetAutoSelection_ReturnsResultWithCandidatesAndReason()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            DeviceName = "Test GPU",
            TotalMemoryBytes = 12L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 11L * 1024 * 1024 * 1024,
        };

        var result = GgufModelRegistry.GetAutoSelection(gpu);

        result.Should().NotBeNull();
        result.Selected.Should().NotBeNull();
        result.AvailableVramBytes.Should().BeGreaterThan(0);
        result.BudgetContextLength.Should().BeGreaterThan(0);
        result.Reason.Should().BeOneOf(
            ModelSelectionReason.Fits,
            ModelSelectionReason.FallbackToSmallest);
        result.Candidates.Should().NotBeEmpty();
        result.Candidates.Should().AllSatisfy(c =>
        {
            c.Model.Should().NotBeNull();
            c.WeightsBytes.Should().BeGreaterThan(0);
            c.KvCacheBytes.Should().BeGreaterThan(0);
            c.TotalBytes.Should().Be(c.WeightsBytes + c.KvCacheBytes);
        });
    }

    [Fact]
    public void GetAutoSelection_4GBVram_SelectsFast()
    {
        // 4GB card, 3GB free. The choice reads the total only.
        // Windows (≤4GB, low-VRAM): budget = 4×0.75 = 3.0GB. Elsewhere: 4×0.85 = 3.4GB.
        // entry (1.5GB + ~0.75GB KV = 2.25GB) fits on both platforms.
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            DeviceName = "NVIDIA RTX 4060 Laptop GPU",
            TotalMemoryBytes = 4L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 3L * 1024 * 1024 * 1024,
        };

        var result = GgufModelRegistry.GetAutoSelection(gpu);

        result.Selected.AliasName.Should().Be("gguf:entry");
        result.Reason.Should().Be(ModelSelectionReason.Fits);
    }

    [Fact]
    public void GetAutoSelection_KvCacheCountedInBudget()
    {
        // 6.5GB total, 5.0GB free (non-low-VRAM card, margin 15%).
        // budget = 6.5 × 0.85 = 5.525GB (free memory does not enter the choice).
        // balanced (Qwen3.5-9B, 32 KiB/token): 5.7GB weights + 0.13GB KV @ 4096 does NOT fit.
        // basic (Qwen3.5-4B, 32 KiB/token — 8 of 33 layers keep a cache): 3.0GB + 0.13GB fits.
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            DeviceName = "Test 6.5GB",
            TotalMemoryBytes = (long)(6.5 * 1024L * 1024 * 1024),
            FreeMemoryBytes = (long)(5.0 * 1024L * 1024 * 1024),
        };

        var result = GgufModelRegistry.GetAutoSelection(gpu);

        result.Selected.AliasName.Should().Be("gguf:basic",
            because: "with KV cache @ 4096 included, balanced (5.83GB) exceeds the 5.525GB budget");
        result.Reason.Should().Be(ModelSelectionReason.Fits);
    }

    [Fact]
    public void Resolve_PopulatesAliasName()
    {
        var model = GgufModelRegistry.Resolve("gguf:gemma4-e4b");
        model.Should().NotBeNull();
        model!.AliasName.Should().Be("gguf:gemma4-e4b");
    }

    [Fact]
    public void GetAutoModel_LargeVram_SelectsLargestFitting()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 24L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 22L * 1024 * 1024 * 1024
        };

        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.Should().NotBeNull();
    }

    [Fact]
    public void GetAutoModel_LargeVram_SelectsQuality()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 24L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 24L * 1024 * 1024 * 1024
        };
        // 24GB × 0.85 = 20.4GB budget. Auto pool (qwen3-*):
        // - qwen3.6-35b-a3b-q4_k_m excluded from pool; not considered
        // - advanced (17.7GB + ~1.25GB KV = 18.95GB) → fits
        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.ParameterCount.Should().Be(35_000_000_000);
    }

    [Fact]
    public void GetAutoModel_12GBVram_SelectsBalanced()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 12L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 11L * 1024 * 1024 * 1024
        };
        // budget = min(12 × 0.85, 11 × 0.95) = min(10.2GB, 10.45GB) = 10.2GB (totalCap binding).
        // balanced (5.7GB Q4_K_M + 0.13GB KV ≈ 5.8GB) fits. advanced (~19GB) doesn't fit.
        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.QuantizationType.Should().Be("Q4_K_M");
        model.ParameterCount.Should().Be(9_000_000_000);
    }

    [Fact]
    public void GetAutoModel_6GBVram_SelectsDefault()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 6L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 5L * 1024 * 1024 * 1024
        };
        // Windows (≤6GB, low-VRAM margin 25%): budget = min(6×0.75, 5×0.95) = min(4.5, 4.75) = 4.5GB.
        // Linux (margin 15%): budget = min(6×0.85, 5×0.95) = min(5.1, 4.75) = 4.75GB.
        // basic (3.0GB + ~1.25GB KV ≈ 4.25GB) fits on both platforms.
        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.QuantizationType.Should().Be("Q4_K_M");
        model.ParameterCount.Should().Be(4_000_000_000);
    }

    [Fact]
    public void GetAutoModel_8GBVram_4kContext_SelectsBalanced()
    {
        // budget = min(8 × 0.85, 7.5 × 0.95) = min(6.8, 7.125) = 6.8GB (totalCap is binding here).
        // At the default 4,096-token budget context balanced (Qwen3.5-9B: 5.7GB + 0.13GB KV) fits — the KV cache
        // is sized from the file's layout (8 of 32 layers keep one), not from the hidden size.
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 8L * 1024 * 1024 * 1024,
            FreeMemoryBytes = (long)(7.5 * 1024 * 1024 * 1024)
        };
        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.QuantizationType.Should().Be("Q4_K_M");
        model.ParameterCount.Should().Be(9_000_000_000);
    }

    [Fact]
    public void GetAutoSelection_8GBVram_16kContext_PicksTheModelWhoseCacheFits()
    {
        // Same 8GB card, sized for 65,536 tokens: Qwen3.5-9B keeps 32 KiB/token like the 4B (2.0GB → 7.7GB total, over
        // 6.8GB); Qwen3.5-4B (3.0GB → 5.0GB) fits and gets the whole context. (The 8B this alias held before kept
        // 144 KiB/token and was already out at 16,384 tokens.)
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 8L * 1024 * 1024 * 1024,
            FreeMemoryBytes = (long)(7.5 * 1024 * 1024 * 1024)
        };

        var result = GgufModelRegistry.GetAutoSelection(gpu, budgetContextLength: 65_536);

        result.Selected.AliasName.Should().Be("gguf:basic");
        result.Reason.Should().Be(ModelSelectionReason.Fits);
    }

    [Fact]
    public void GetAutoModel_8GBVram_LowFree_SelectsSameAsIdleGpu()
    {
        // 8GB total. Another process holds most of it at the moment of the choice.
        // The choice is made against 8 × 0.85 = 6.8GB either way, so a second process on the same host
        // names the same model as the first, and a status read agrees with the load that follows it.
        GpuInfo Gpu(long freeBytes) => new()
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 8L * 1024 * 1024 * 1024,
            FreeMemoryBytes = freeBytes
        };

        var idle = GgufModelRegistry.GetAutoSelection(Gpu(8L * 1024 * 1024 * 1024 - 300L * 1024 * 1024));
        var busy = GgufModelRegistry.GetAutoSelection(Gpu(1L * 1024 * 1024 * 1024));

        busy.Selected.RepoId.Should().Be(idle.Selected.RepoId);
        busy.Selected.DefaultFile.Should().Be(idle.Selected.DefaultFile);
        busy.AvailableVramBytes.Should().Be(idle.AvailableVramBytes);
        busy.Selected.ParameterCount.Should().Be(9_000_000_000,
            because: "balanced (5.83GB with its cache) fits the 6.8GB budget");
    }

    [Fact]
    public void GetAutoModel_TinyVram_SelectsSmallest()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Intel,
            TotalMemoryBytes = 2L * 1024 * 1024 * 1024
        };
        // 2GB × 0.85 = 1.7GB → nothing in auto pool fits → fallback to smallest (entry: ~2.25GB total)
        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.AliasName.Should().Be("gguf:entry");
    }

    [Fact]
    public void GetAutoModel_CpuOnly_SelectsSmallest()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Unknown
        };
        // CPU-only → 0 VRAM → nothing fits → fallback to smallest in auto pool (entry)
        var model = GgufModelRegistry.GetAutoModel(gpu);
        model.AliasName.Should().Be("gguf:entry");
    }

    // ─── D3: RAM-aware selection (CPU / low-VRAM, high-RAM machines) ───

    [Fact]
    public void GetAutoSelection_NoVramButAmpleRam_SelectsLargestRamFittingModel()
    {
        // Discovery case: integrated GPU (~0 usable VRAM) but 32GB system RAM.
        // Should NOT fall back to smallest — RAM holds a much larger model on CPU.
        var gpu = new GpuInfo { Vendor = GpuVendor.Intel, TotalMemoryBytes = 128L * 1024 * 1024 };
        var result = GgufModelRegistry.GetAutoSelection(
            gpu, systemRamBytes: 32L * 1024 * 1024 * 1024,
            GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null);

        result.Reason.Should().Be(ModelSelectionReason.FitsInSystemRam);
        // 32GB: min(32 - 4 reserved, 32 × 50%) = 16GB RAM budget; the largest auto-pool model within it wins.
        // The ~18GB advanced would fit 28GB, but a default must not take most of a shared machine's memory.
        result.Selected.AliasName.Should().Be("gguf:balanced");
        result.AvailableSystemRamBytes.Should().Be(16L * 1024 * 1024 * 1024);
    }

    [Fact]
    public void GetAutoSelection_NoVramAndVeryLargeRam_SelectsTheLargeModel()
    {
        // 64GB: min(60, 32) = 32GB budget — the large model now takes at most half the machine.
        var gpu = new GpuInfo { Vendor = GpuVendor.Unknown };
        var result = GgufModelRegistry.GetAutoSelection(
            gpu, systemRamBytes: 64L * 1024 * 1024 * 1024,
            GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null);

        result.Reason.Should().Be(ModelSelectionReason.FitsInSystemRam);
        result.Selected.AliasName.Should().Be("gguf:advanced");
        result.AvailableSystemRamBytes.Should().Be(32L * 1024 * 1024 * 1024);
    }

    [Fact]
    public void GetAutoSelection_NoVramButAmpleRam_ResponsiveGoal_SelectsTheSmallestModel()
    {
        // Same host as above: Quality takes the 8B the RAM holds, Responsive the smallest (a person waits on the CPU).
        var gpu = new GpuInfo { Vendor = GpuVendor.Intel, TotalMemoryBytes = 128L * 1024 * 1024 };
        var result = GgufModelRegistry.GetAutoSelection(
            gpu, systemRamBytes: 32L * 1024 * 1024 * 1024,
            GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null, AutoSelectionGoal.Responsive);

        result.Reason.Should().Be(ModelSelectionReason.FitsInSystemRam);
        result.Goal.Should().Be(AutoSelectionGoal.Responsive);
        result.Selected.AliasName.Should().Be("gguf:entry");
    }

    [Fact]
    public void GetAutoSelection_VramFits_ResponsiveGoal_StillTakesTheLargestVramFit()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 8L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 7L * 1024 * 1024 * 1024
        };
        var ram = 32L * 1024 * 1024 * 1024;
        var quality = GgufModelRegistry.GetAutoSelection(gpu, ram, GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null);
        var responsive = GgufModelRegistry.GetAutoSelection(
            gpu, ram, GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null, AutoSelectionGoal.Responsive);

        quality.Reason.Should().Be(ModelSelectionReason.Fits);
        responsive.Selected.AliasName.Should().Be(quality.Selected.AliasName, "the goal only decides the RAM path");
    }

    [Fact]
    public void GetAutoSelection_VramFits_QuickStartGoal_TakesTheSmallestDownloadThatFits()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 8L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 7L * 1024 * 1024 * 1024
        };
        var ram = 32L * 1024 * 1024 * 1024;
        var quality = GgufModelRegistry.GetAutoSelection(gpu, ram, GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null);
        var quick = GgufModelRegistry.GetAutoSelection(
            gpu, ram, GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null, AutoSelectionGoal.QuickStart);

        quick.Reason.Should().Be(ModelSelectionReason.Fits);
        quick.Goal.Should().Be(AutoSelectionGoal.QuickStart);
        var fitting = quick.Candidates.Where(c => c.Fits).ToList();
        fitting.Count.Should().BeGreaterThan(1, "the host must hold more than one candidate for the goals to differ");
        quick.Selected.AliasName.Should().Be(fitting.MinBy(c => c.WeightsBytes)!.Model.AliasName);
        quick.Selected.AliasName.Should().NotBe(quality.Selected.AliasName, "Quality takes the largest that fits");
    }

    [Fact]
    public void GetAutoSelection_NoVramButAmpleRam_QuickStartGoal_TakesTheSmallestDownloadTheRamHolds()
    {
        var gpu = new GpuInfo { Vendor = GpuVendor.Intel, TotalMemoryBytes = 128L * 1024 * 1024 };
        var result = GgufModelRegistry.GetAutoSelection(
            gpu, systemRamBytes: 32L * 1024 * 1024 * 1024,
            GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null, AutoSelectionGoal.QuickStart);

        result.Reason.Should().Be(ModelSelectionReason.FitsInSystemRam);
        result.Selected.AliasName.Should().Be(
            result.Candidates.Where(c => c.FitsInSystemRam).MinBy(c => c.WeightsBytes)!.Model.AliasName);
    }

    [Theory]
    [InlineData(4L, 0L)]    // at or below the reserve: nothing
    [InlineData(6L, 2L)]    // small host: the reserve binds (6 - 4 < 3)
    [InlineData(8L, 4L)]    // the two limits meet
    [InlineData(16L, 8L)]   // the share binds (16 - 4 = 12 > 8)
    [InlineData(32L, 16L)]
    public void SystemRamBudget_IsTheSmallerOfReserveAndShare(long ramGb, long expectedGb)
    {
        const long Gb = 1024L * 1024 * 1024;
        GgufModelRegistry.SystemRamBudgetBytes(ramGb * Gb).Should().Be(expectedGb * Gb);
    }

    [Fact]
    public void GetAutoSelection_VramFits_PrefersVramOverRam()
    {
        // A GPU with enough VRAM keeps the VRAM (full-GPU) path even when RAM is also ample.
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 8L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 7L * 1024 * 1024 * 1024
        };
        var result = GgufModelRegistry.GetAutoSelection(
            gpu, systemRamBytes: 64L * 1024 * 1024 * 1024,
            GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null);

        result.Reason.Should().Be(ModelSelectionReason.Fits);
    }

    [Fact]
    public void GetAutoSelection_LowVramAndLowRam_FallsBackToSmallest()
    {
        // Neither VRAM nor RAM can hold the smallest model → genuine fallback.
        var gpu = new GpuInfo { Vendor = GpuVendor.Unknown };
        var result = GgufModelRegistry.GetAutoSelection(
            gpu, systemRamBytes: 4L * 1024 * 1024 * 1024, // 4GB - 4GB reserved = 0 RAM budget
            GgufModelRegistry.DefaultBudgetContextLength, excludeKnownIssues: null);

        result.Reason.Should().Be(ModelSelectionReason.FallbackToSmallest);
        result.Selected.AliasName.Should().Be("gguf:entry");
    }

    [Fact]
    public void GetAutoSelection_GpuOnlyOverload_IgnoresRam_StaysSmallest()
    {
        // The GPU-only overload has no RAM info → RAM fallback disabled → smallest (unchanged behavior).
        var gpu = new GpuInfo { Vendor = GpuVendor.Unknown };
        var result = GgufModelRegistry.GetAutoSelection(gpu);

        result.Reason.Should().Be(ModelSelectionReason.FallbackToSmallest);
        result.AvailableSystemRamBytes.Should().Be(0);
    }

    [Fact]
    public void XLargeModel_HasSplitShardConfiguration()
    {
        var model = GgufModelRegistry.Resolve("gguf:frontier");
        model.Should().NotBeNull();
        model!.ShardCount.Should().Be(3);
        model.DefaultFile.Should().Contain("-00001-of-00003");
        model.DefaultFile.Should().StartWith("Q4_K_M/");
    }

    [Fact]
    public void GetAutoSelection_AliasName_IsResolvable()
    {
        // Regression for v0.29.0 → v0.30.0 fix: LoadAutoAsync passes
        // selection.Selected.AliasName (not RepoId) downstream so the loader can
        // re-resolve it to the registry entry's DefaultFile. If AliasName is
        // empty or not in the registry, the loader falls through to
        // GgufFileSelector which can pick bf16 on small-VRAM hosts.
        var lowVram = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 4L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 3L * 1024 * 1024 * 1024,
        };
        var highVram = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 24L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 22L * 1024 * 1024 * 1024,
        };

        foreach (var gpu in new[] { lowVram, highVram })
        {
            var selection = GgufModelRegistry.GetAutoSelection(gpu);
            selection.Selected.AliasName.Should().NotBeNullOrEmpty(
                because: "LoadAutoAsync needs an alias to round-trip through Resolve");

            var roundTripped = GgufModelRegistry.Resolve(selection.Selected.AliasName);
            roundTripped.Should().NotBeNull(
                because: "the alias from GetAutoSelection must be resolvable via Resolve");
            roundTripped!.DefaultFile.Should().Be(selection.Selected.DefaultFile,
                because: "round-trip must preserve the exact DefaultFile to avoid bf16 fallback");
        }
    }

    [Theory]
    [InlineData("gguf:gemma4-e4b", true)]
    [InlineData("gguf:gemma4-e2b", true)]
    [InlineData("gguf:gemma4-26b-a4b", true)]
    [InlineData("gguf:frontier", true)]
    [InlineData("default", false)] // Plain aliases are reserved for ONNX
    [InlineData("fast", false)]    // Plain aliases are reserved for ONNX
    [InlineData("unknown", false)]
    public void IsAlias_ReturnsCorrectResult(string value, bool expected)
    {
        var result = GgufModelRegistry.IsAlias(value);

        result.Should().Be(expected);
    }

    [Theory]
    [InlineData("gguf:gemma4-e2b")]
    [InlineData("gguf:gemma4-e4b")]
    [InlineData("gguf:gemma4-e4b-q8_0")]
    [InlineData("gguf:gemma4-26b-a4b")]
    [InlineData("gguf:gemma4-31b")]
    public void Gemma4Models_HaveToolUseKnownIssue(string alias)
    {
        var model = GgufModelRegistry.Resolve(alias);

        model.Should().NotBeNull();
        model!.KnownIssues.Should().Contain(GgufModelKnownIssues.ToolUseUnreliableQ4,
            because: $"{alias} is a Gemma 4 Q4_K_M model affected by llama.cpp #21375/#21882");
        model.KnownIssues.Should().Contain(GgufModelKnownIssues.InstructionFollowingUnreliableQ4);
    }

    [Fact]
    public void NonGemma4Models_HaveNoKnownIssues()
    {
        var model = GgufModelRegistry.Resolve("gguf:frontier");

        model.Should().NotBeNull();
        model!.KnownIssues.Should().BeEmpty(
            because: "gguf:frontier (Qwen 3.5) has no known llama.cpp compatibility issues");
    }

    [Fact]
    public void GetAutoSelection_ExcludeToolUseUnreliable_FiltersOutAllGemma4()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 24L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 24L * 1024 * 1024 * 1024,
        };

        var result = GgufModelRegistry.GetAutoSelection(
            gpu,
            GgufModelRegistry.DefaultBudgetContextLength,
            excludeKnownIssues: [GgufModelKnownIssues.ToolUseUnreliableQ4]);

        result.Selected.KnownIssues.Should().NotContain(GgufModelKnownIssues.ToolUseUnreliableQ4,
            because: "excluded models should not be selected");
        result.Selected.ChatFormat.Should().NotBe("gemma4",
            because: "all Gemma 4 entries are excluded");
    }

    [Fact]
    public void GetAutoSelection_NullExcludeList_BehavesLikeOriginalOverload()
    {
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 24L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 24L * 1024 * 1024 * 1024,
        };

        var withNull = GgufModelRegistry.GetAutoSelection(gpu, GgufModelRegistry.DefaultBudgetContextLength, null);
        var withoutParam = GgufModelRegistry.GetAutoSelection(gpu, GgufModelRegistry.DefaultBudgetContextLength);

        withNull.Selected.AliasName.Should().Be(withoutParam.Selected.AliasName);
        withNull.Reason.Should().Be(withoutParam.Reason);
    }

    [Theory]
    [InlineData("gguf:entry")]
    [InlineData("gguf:basic")]
    [InlineData("gguf:balanced")]
    [InlineData("gguf:advanced")]
    [InlineData("gguf:qwen3.6-35b-a3b-q4_k_m")]
    public void Qwen3Models_HaveValidChatFormat(string alias)
    {
        var model = GgufModelRegistry.Resolve(alias);

        model.Should().NotBeNull();
        model!.ChatFormat.Should().Be("chatml",
            because: $"{alias} uses ChatML format");
    }

    [Theory]
    [InlineData("gguf:basic")]
    [InlineData("gguf:advanced")]
    [InlineData("gguf:qwen3.6-35b-a3b-q4_k_m")]
    public void Qwen3ThinkingModels_HaveThinkingEnabledByDefaultTag(string alias)
    {
        var model = GgufModelRegistry.Resolve(alias);

        model.Should().NotBeNull();
        model!.KnownIssues.Should().Contain(GgufModelKnownIssues.ThinkingEnabledByDefault,
            because: $"{alias} generates <think> blocks by default");
    }

    [Theory]
    [InlineData("gguf:entry")]
    [InlineData("gguf:balanced")]
    public void Qwen3NonThinkingModels_HaveNoThinkingTag(string alias)
    {
        var model = GgufModelRegistry.Resolve(alias);

        model.Should().NotBeNull();
        model!.KnownIssues.Should().NotContain(GgufModelKnownIssues.ThinkingEnabledByDefault,
            because: $"{alias} does not generate think blocks by default");
    }

    [Fact]
    public void Qwen3AutoPool_ContainsExactlyFourAliases()
    {
        var pool = GgufModelRegistry.GetAutoSelectionAliases();

        pool.Should().HaveCount(4);
        pool.Should().Contain("gguf:entry");
        pool.Should().Contain("gguf:basic");
        pool.Should().Contain("gguf:balanced");
        pool.Should().Contain("gguf:advanced");
        pool.Should().NotContain("gguf:qwen3.6-35b-a3b-q4_k_m",
            because: "qwen3.6-35b-a3b-q4_k_m (23.35GB) exceeds the 24GB × 85% = 20.4GB budget threshold");
    }

    [Fact]
    public void GetAutoSelection_ExcludeThinking_SelectsNonThinkingModel()
    {
        // 24GB card: budget = 20.4GB. Pool after excluding ThinkingEnabledByDefault:
        // entry (~2.25GB) and balanced (~5.8GB) remain.
        // balanced is larger and fits → selected.
        var gpu = new GpuInfo
        {
            Vendor = GpuVendor.Nvidia,
            TotalMemoryBytes = 24L * 1024 * 1024 * 1024,
            FreeMemoryBytes = 24L * 1024 * 1024 * 1024,
        };

        var result = GgufModelRegistry.GetAutoSelection(
            gpu,
            GgufModelRegistry.DefaultBudgetContextLength,
            excludeKnownIssues: [GgufModelKnownIssues.ThinkingEnabledByDefault]);

        result.Selected.AliasName.Should().Be("gguf:balanced",
            because: "balanced is the largest non-thinking model that fits in 20.4GB");
        result.Selected.KnownIssues.Should().NotContain(GgufModelKnownIssues.ThinkingEnabledByDefault);
    }

    [Theory]
    [InlineData("gguf:entry")]
    [InlineData("gguf:balanced")]
    public void Qwen3FastAndBalanced_HaveNoKnownIssues(string alias)
    {
        var model = GgufModelRegistry.Resolve(alias);

        model.Should().NotBeNull();
        model!.KnownIssues.Should().BeEmpty(
            because: $"{alias} has no known compatibility issues");
    }

    [Theory]
    [InlineData("gguf:fast")]
    [InlineData("gguf:default")]
    [InlineData("gguf:quality")]
    [InlineData("gguf:large")]
    public void Resolve_OldUnprefixedTierAliases_ReturnsNull(string alias)
    {
        var result = GgufModelRegistry.Resolve(alias);

        result.Should().BeNull(
            because: $"the adjective alias '{alias}' is retired: the rungs are gguf:entry … gguf:frontier and the other models are named for themselves");
    }
}
