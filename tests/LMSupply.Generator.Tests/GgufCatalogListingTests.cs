using System.Text.Json;
using AwesomeAssertions;
using LMSupply.Core.Download;
using LMSupply.Generator.Gguf;
using Xunit;

namespace LMSupply.Generator.Tests;

/// <summary>
/// The size a screen states from the catalog is the size the load downloads: every entry's estimate is the length of its
/// default file, and the offline estimate follows the load to a smaller quantization when the default does not fit.
/// </summary>
public sealed class GgufCatalogListingTests
{
    private const long GiB = 1024L * 1024 * 1024;

    private static IEnumerable<GgufModelInfo> Catalog => GgufModelRegistry.GetAllModels();

    [Fact]
    public void EveryEstimate_IsTheLengthOfTheDefaultFile()
    {
        Catalog.Should().NotBeEmpty();
        foreach (var model in Catalog)
        {
            var group = GgufCatalogListing.Find(model.RepoId)?
                .SingleOrDefault(g => g.PrimaryFileName == Path.GetFileName(model.DefaultFile));

            group.Should().NotBeNull($"{model.RepoId} must have its default file recorded");
            model.EstimatedSizeBytes.Should().Be(group!.TotalSizeBytes, $"{model.DefaultFile} is what the entry names");
            group.Parts.Count.Should().Be(model.ShardCount ?? 1);
        }
    }

    [Fact]
    public void TheRecordedListing_HoldsOnlyFilesALoadMayPick()
        => GgufCatalogListing.Files.Values.SelectMany(f => f).Should()
            .OnlyContain(f => f.SizeBytes > 0 && !GgufModelDownloader.IsCompanionFile(f.FileName));

    [Fact]
    public void TheEstimate_IsTheSmallerQuantization_WhenTheDefaultDoesNotFit()
    {
        var model = GgufModelRegistry.Resolve("gguf:balanced")!;
        var listed = GgufCatalogListing.Find(model.RepoId)!;

        long? Estimate(long vram) => GgufModelDownloader.EstimateRegistryDownloadBytes(
            model, [], listed, new AvailableMemory(vram, 64 * GiB, 4096), vramOnly: true);

        Estimate(24 * GiB).Should().Be(model.EstimatedSizeBytes, "the default fits");

        var tight = new AvailableMemory(6 * GiB, 64 * GiB, 4096);
        var picked = GgufModelDownloader.DecideRegistryFile(model, listed, tight, vramOnly: true).FileName;
        picked.Should().NotBe(model.DefaultFile, "this budget must be one the default does not fit");
        Estimate(6 * GiB).Should().Be(listed.Single(g => g.PrimaryFileName == picked).TotalSizeBytes)
            .And.BeLessThan(model.EstimatedSizeBytes!.Value);
    }

    [Fact]
    public void TheEstimate_OfASplitModel_IsEveryShard()
    {
        var model = GgufModelRegistry.Resolve("gguf:frontier")!;

        GgufModelDownloader.EstimateRegistryDownloadBytes(
                model, [], GgufCatalogListing.Find(model.RepoId), new AvailableMemory(6 * GiB, 64 * GiB, 4096), vramOnly: true)
            .Should().Be(model.EstimatedSizeBytes);
    }

    [Fact]
    public void ThePublicEstimate_AnswersFromAnEmptyCache_AndIsNullOutsideTheCatalog()
    {
        var options = new GeneratorOptions
        {
            CacheDirectory = Path.Combine(Path.GetTempPath(), "lmsupply-estimate-" + Guid.NewGuid().ToString("N")),
        };

        LocalGenerator.EstimateDownloadSizeBytes("gguf:balanced", options).Should().BePositive();
        LocalGenerator.EstimateDownloadSizeBytes("example-org/Some-Model-GGUF", options).Should().BeNull();
    }

    /// <summary>Compares the recorded listing with the live repositories. LocalOnly keeps it out of CI.</summary>
    [Fact]
    [Trait("Category", "LocalOnly")]
    public async Task TheRecordedListing_IsWhatTheRepositoriesHold()
    {
        using var http = new HttpClient();
        foreach (var (repo, recorded) in GgufCatalogListing.Files)
        {
            using var json = JsonDocument.Parse(await http.GetStringAsync(
                new Uri($"https://huggingface.co/api/models/{repo}/tree/main?recursive=1"), TestContext.Current.CancellationToken));
            var live = json.RootElement.EnumerateArray()
                .Select(e => new GgufRawFile(Path.GetFileName(e.GetProperty("path").GetString()!), e.GetProperty("size").GetInt64()))
                .Where(f => f.FileName.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) && !GgufModelDownloader.IsCompanionFile(f.FileName));

            recorded.Should().BeEquivalentTo(live, $"{repo} is recorded in GgufCatalogListing (scripts/update-gguf-catalog-listing.ps1 rewrites it)");
        }
    }
}
