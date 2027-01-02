using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc.Testing;

namespace LMSupply.Integration.Tests.Functional;

/// <summary>
/// The console's registry listing names what each domain actually loads. Six of its lists were hand-written and had drifted to
/// repositories the library never loads (Tesseract for OCR, YOLOv8 for the detector, SAM ViT for the segmenter, openai/whisper-*
/// for the transcriber, a missing opus-mt-en-ko for the translator).
/// </summary>
[Trait("Category", "Functional")]
[Trait("Domain", "ConsoleHost")]
public sealed class ConsoleRegistryListingTests(WebApplicationFactory<Program> factory) : IClassFixture<WebApplicationFactory<Program>>
{
    public static TheoryData<string, string[]> RegistryDomains => new()
    {
        { "transcriber", [.. LMSupply.Transcriber.LocalTranscriber.Registry.GetAvailableModels().Select(m => m.Id)] },
        { "synthesizer", [.. LMSupply.Synthesizer.LocalSynthesizer.Registry.GetAvailableModels().Select(m => m.Id)] },
        { "translator", [.. LMSupply.Translator.LocalTranslator.Registry.GetAvailableModels().Select(m => m.Id)] },
        { "detector", [.. LMSupply.Detector.LocalDetector.Registry.GetAvailableModels().Select(m => m.Id.Split(':')[0])] },
        { "segmenter", [.. LMSupply.Segmenter.LocalSegmenter.Registry.GetAvailableModels().Select(m => m.Id)] },
    };

    [Theory]
    [MemberData(nameof(RegistryDomains))]
    public async Task EveryListedRepository_IsOneTheDomainLoads(string type, string[] registryRepos)
    {
        using var client = factory.CreateClient();
        var json = await client.GetFromJsonAsync<JsonElement>($"/api/registry/models/{type}", TestContext.Current.CancellationToken);

        var listed = json.GetProperty("models").EnumerateArray().Select(m => m.GetProperty("repoId").GetString()!).ToList();

        Assert.NotEmpty(listed);
        Assert.All(listed, repo => Assert.Contains(repo, registryRepos));
    }

    /// <summary>
    /// Models that share a repository are each listed: the synthesizer's voices all live in one.
    /// </summary>
    [Fact]
    public async Task EveryVoiceOfTheSynthesizer_IsListed()
    {
        using var client = factory.CreateClient();
        var json = await client.GetFromJsonAsync<JsonElement>("/api/registry/models/synthesizer", TestContext.Current.CancellationToken);

        var listed = json.GetProperty("models").EnumerateArray().Select(m => m.GetProperty("aliasName").GetString()!).ToList();

        Assert.Equal(["default", "lessac", "ryan", "amy", "british", "korean", "chinese", "supertonic"], listed);
    }

    /// <summary>
    /// A model is found by its catalog key, which names one voice where the repository id names seven.
    /// </summary>
    [Fact]
    public async Task AModel_IsFoundByItsCatalogKey()
    {
        using var client = factory.CreateClient();
        var json = await client.GetFromJsonAsync<JsonElement>(
            "/v1/models/rhasspy/piper-voices:ko/ko_KR/kss/medium", TestContext.Current.CancellationToken);

        Assert.Equal("korean", json.GetProperty("id").GetString());
    }

    public static TheoryData<string> SystemAliasesOfEveryDomain()
    {
        IAliasRegistry[] registries =
        [
            LMSupply.Embedder.LocalEmbedder.Registry, LMSupply.Reranker.LocalReranker.Registry,
            LMSupply.Generator.LocalGenerator.Registry, LMSupply.Transcriber.LocalTranscriber.Registry,
            LMSupply.Captioner.LocalCaptioner.Registry, LMSupply.Segmenter.LocalSegmenter.Registry,
            LMSupply.Detector.LocalDetector.Registry,
        ];
        var data = new TheoryData<string>();
        foreach (var name in registries.SelectMany(r => r.GetAliases())
                     .Where(a => a.Kind == AliasKind.System && a.Name != "auto")
                     .Select(a => a.Name).Distinct(StringComparer.OrdinalIgnoreCase))
            data.Add(name);
        return data;
    }

    /// <summary>
    /// A model several aliases stand for is listed once, under its first alias; every alias still finds it, the way the
    /// loader resolves every alias.
    /// </summary>
    [Theory]
    [MemberData(nameof(SystemAliasesOfEveryDomain))]
    public async Task EverySystemAlias_IsFound(string alias)
    {
        using var client = factory.CreateClient();
        var response = await client.GetAsync($"/v1/models/{alias}", TestContext.Current.CancellationToken);

        Assert.Equal(System.Net.HttpStatusCode.OK, response.StatusCode);
        var json = await response.Content.ReadFromJsonAsync<JsonElement>(TestContext.Current.CancellationToken);
        Assert.Equal(alias, json.GetProperty("id").GetString(), ignoreCase: true);
    }
}
