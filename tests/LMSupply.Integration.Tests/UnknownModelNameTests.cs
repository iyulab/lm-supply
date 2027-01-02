using AwesomeAssertions;
using LMSupply.Captioner;
using LMSupply.Decider;
using LMSupply.Detector;
using LMSupply.Embedder;
using LMSupply.Exceptions;
using LMSupply.Generator;
using LMSupply.ImageGenerator;
using LMSupply.Reranker;
using LMSupply.Segmenter;
using LMSupply.Synthesizer;
using LMSupply.Transcriber;
using LMSupply.Translator;

namespace LMSupply.Integration.Tests;

/// <summary>
/// A name that stands for no model is told apart from a model that is not downloaded yet, the same way in every domain:
/// an app that offers a download when the model is missing must not offer one for a wrong name.
/// </summary>
public class UnknownModelNameTests : IDisposable
{
    private readonly string _cache = Directory.CreateTempSubdirectory("lmsupply-unknown-name-").FullName;

    public void Dispose()
    {
        Directory.Delete(_cache, recursive: true);
        GC.SuppressFinalize(this);
    }

    private Task<bool> IsDownloaded(string domain, string name)
    {
        var ct = TestContext.Current.CancellationToken;
        return domain switch
        {
            "captioner" => LocalCaptioner.IsModelDownloadedAsync(name, new CaptionerOptions { CacheDirectory = _cache }, ct),
            "decider" => LocalDecider.IsModelDownloadedAsync(name, new DeciderOptions { CacheDirectory = _cache }, ct),
            "detector" => LocalDetector.IsModelDownloadedAsync(name, new DetectorOptions { CacheDirectory = _cache }, ct),
            "embedder" => LocalEmbedder.IsModelDownloadedAsync(name, new EmbedderOptions { CacheDirectory = _cache }, ct),
            "generator" => LocalGenerator.IsModelDownloadedAsync(name, new GeneratorOptions { CacheDirectory = _cache }, ct),
            "imagegenerator" => LocalImageGenerator.IsModelDownloadedAsync(name, new ImageGeneratorOptions { CacheDirectory = _cache }, ct),
            "reranker" => LocalReranker.IsModelDownloadedAsync(name, new RerankerOptions { CacheDirectory = _cache }, ct),
            "segmenter" => LocalSegmenter.IsModelDownloadedAsync(name, new SegmenterOptions { CacheDirectory = _cache }, ct),
            "synthesizer" => LocalSynthesizer.IsModelDownloadedAsync(name, new SynthesizerOptions { CacheDirectory = _cache }, ct),
            "transcriber" => LocalTranscriber.IsModelDownloadedAsync(name, new TranscriberOptions { CacheDirectory = _cache }, ct),
            "translator" => LocalTranslator.IsModelDownloadedAsync(name, new TranslatorOptions { CacheDirectory = _cache }, ct),
            _ => throw new ArgumentOutOfRangeException(nameof(domain)),
        };
    }

    [Theory]
    [InlineData("captioner", "no-such-model")]
    [InlineData("decider", "no-such-model")]
    [InlineData("detector", "no-such-model")]
    [InlineData("embedder", "no-such-model")]
    [InlineData("generator", "gguf:no-such-model")]
    [InlineData("imagegenerator", "no-such-model")]
    [InlineData("reranker", "no-such-model")]
    [InlineData("segmenter", "no-such-model")]
    [InlineData("synthesizer", "no-such-model")]
    [InlineData("transcriber", "no-such-model")]
    [InlineData("translator", "no-such-model")]
    public async Task AskingWhetherAnUnknownNameIsDownloaded_SaysThatTheNameIsUnknown(string domain, string name)
    {
        var error = await Assert.ThrowsAsync<UnknownModelException>(() => IsDownloaded(domain, name));

        error.Replacement.Should().BeNull("the name was never an alias");
        error.RetirementNote.Should().BeNull();
    }

    [Theory]
    [InlineData("detector", "fast", "rt-detr-v2-r34")]
    [InlineData("embedder", "quality", "basic")]
    [InlineData("generator", "gguf:qwen3-fast", "gguf:entry")]
    [InlineData("generator", "quality", "advanced")]
    [InlineData("imagegenerator", "fast", "Preset")]
    [InlineData("reranker", "quality", "balanced")]
    [InlineData("segmenter", "fast", "entry")]
    [InlineData("synthesizer", "fast", "ryan")]
    [InlineData("transcriber", "fast", "entry")]
    [InlineData("captioner", "quality", "basic")]
    public async Task ARetiredName_SaysWhatReplacedIt(string domain, string name, string replacement)
    {
        var error = await Assert.ThrowsAsync<UnknownModelException>(() => IsDownloaded(domain, name));

        error.RetirementNote.Should().NotBeNull().And.Contain("no longer an alias").And.Contain(replacement);
    }

    [Theory]
    [InlineData("detector", "fast", "rt-detr-v2-r34")]
    [InlineData("generator", "gguf:qwen3-large", "gguf:qwen3.6-35b-a3b-q4_k_m")]
    [InlineData("synthesizer", "fast", "ryan")]
    [InlineData("imagegenerator", "fast", null)]
    public async Task Replacement_IsANameToAskForAsItIs(string domain, string name, string? replacement)
    {
        var error = await Assert.ThrowsAsync<UnknownModelException>(() => IsDownloaded(domain, name));

        error.Replacement.Should().Be(replacement);
        if (replacement is not null)
        {
            (await IsDownloaded(domain, replacement)).Should().BeFalse("the catalog knows it, and the cache is empty");
        }
    }

    [Theory]
    [InlineData("captioner", "default")]
    [InlineData("detector", "default")]
    [InlineData("embedder", "default")]
    [InlineData("generator", "gguf:entry")]
    [InlineData("imagegenerator", "default")]
    [InlineData("reranker", "default")]
    [InlineData("segmenter", "default")]
    [InlineData("synthesizer", "default")]
    [InlineData("transcriber", "default")]
    [InlineData("translator", "default")]
    [InlineData("detector", "some-org/some-repository")]
    [InlineData("embedder", "some-org/some-repository")]
    [InlineData("decider", "some-org/some-repository-GGUF")]
    public async Task AModelThatIsOnlyNotDownloaded_IsStillFalse(string domain, string name)
        => (await IsDownloaded(domain, name)).Should().BeFalse();

    [Fact]
    public async Task LoadingWithDownloadsOff_TellsAWrongNameFromAMissingModel()
    {
        var options = new DetectorOptions { CacheDirectory = _cache, DisableAutoDownload = true };
        var ct = TestContext.Current.CancellationToken;

        await Assert.ThrowsAsync<UnknownModelException>(() => LocalDetector.LoadAsync("fast", options, cancellationToken: ct));
        var missing = await Assert.ThrowsAsync<ModelNotFoundException>(() => LocalDetector.LoadAsync("rt-detr-v2-r34", options, cancellationToken: ct));
        missing.Should().NotBeOfType<UnknownModelException>();
    }
}
