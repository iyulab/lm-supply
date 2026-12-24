using System.Net;
using System.Text;
using AwesomeAssertions;
using LMSupply.Download;
using LMSupply.Exceptions;
using LMSupply.Generator.Gguf;
using LMSupply.Generator.Internal;
using LMSupply.Generator.Internal.Llama;
using LMSupply.Generator.Models;
using LMSupply.Llama.Server;
using Xunit;

namespace LMSupply.Generator.Tests;

/// <summary>
/// <see cref="GeneratorOptions.ImageInput"/>: the projector a vision model needs comes with the model, an image reaches the
/// server, and a model that cannot read one says so instead of answering without it.
/// </summary>
public sealed class ImageInputTests : IDisposable
{
    private const string Repo = "example-org/Vision-GGUF";
    private const string Image = "data:image/png;base64,AAAA";
    private readonly string _cache = Path.Combine(Path.GetTempPath(), "lmsupply-image-" + Guid.NewGuid().ToString("N"));

    public ImageInputTests() => Directory.CreateDirectory(_cache);

    public void Dispose() => Directory.Delete(_cache, recursive: true);

    [Fact]
    public void AnImage_IsSentAsAPartInItsPlace()
    {
        var message = ChatMessage.UserWithContent(
            [new TextContentPart("Before"), new ImageContentPart { Url = Image }, new TextContentPart("after")]);

        Sent(message).Parts!.Select(p => p.Text ?? p.ImageUrl).Should().Equal("Before", Image, "after");
        Sent(message, withImages: false).Parts.Should().BeNull("counting renders the text alone");
        Sent(message, withImages: false).Content.Should().Be("Before after");
        Sent(ChatMessage.User("hello")).Parts.Should().BeNull();
    }

    [Theory]
    [InlineData("mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf", "mmproj-Q8_0.gguf")]
    [InlineData("mmproj-BF16.gguf", "mmproj-BF16.gguf", "mmproj-F32.gguf")]
    [InlineData("mmproj-Q8_0.gguf", "mmproj-F32.gguf", "mmproj-Q8_0.gguf")]
    [InlineData("Vision-GGUF-mmproj.gguf", "Vision-GGUF.gguf", "Vision-GGUF-mmproj.gguf")]
    [InlineData(null, "Vision-Q4_K_M.gguf", "README.md")]
    public void OfSeveralProjectors_The16BitOneIsTaken(string? expected, params string[] files) =>
        ImageInput.ChooseProjector(files.Select((name, i) => (name, (long)i + 1))).Should().Be(expected);

    [Fact]
    public async Task TheProjector_IsPartOfTheDownload()
    {
        var hub = new Hub(("Vision-GGUF-mmproj.gguf", 80), ("Vision-GGUF.gguf", 100));

        var plan = await Plan(new GeneratorOptions { ImageInput = true }, hub);
        var textOnly = await Plan(new GeneratorOptions(), hub);

        plan.Files.Select(f => f.Path).Should().Equal("Vision-GGUF.gguf", "Vision-GGUF-mmproj.gguf");
        plan.TotalBytes.Should().Be(180);
        textOnly.Files.Select(f => f.Path).Should().Equal(["Vision-GGUF.gguf"], "a projector is never taken for the model");
    }

    [Fact]
    public async Task ANamedProjector_IsTheOneTaken_AndAPathOfTheCallersNeedsNoDownload()
    {
        var hub = new Hub(("model-Q4_K_M.gguf", 100), ("mmproj-F16.gguf", 80), ("mmproj-Q8_0.gguf", 40));

        (await Plan(new GeneratorOptions { ImageInput = true, ImageProjectorFile = "mmproj-Q8_0.gguf" }, hub)).TotalBytes.Should().Be(140);
        (await Plan(new GeneratorOptions { ImageInput = true, LlamaOptions = new() { MultimodalProjector = "mine.gguf" } }, hub))
            .TotalBytes.Should().Be(100);
    }

    [Fact]
    public async Task ARepositoryWithoutAProjector_IsRefusedByName()
    {
        var plan = () => Plan(new GeneratorOptions { ImageInput = true }, new Hub(("model-Q4_K_M.gguf", 100)));

        (await plan.Should().ThrowAsync<ModelNotFoundException>()).WithMessage($"*{Repo}*no image projector*");
    }

    [Fact]
    public async Task AModelWithoutItsProjector_IsNotDownloadedForImageInput()
    {
        var options = new GeneratorOptions { CacheDirectory = _cache, ImageInput = true };
        Put("Vision-GGUF.gguf");

        (await LocalGenerator.IsModelDownloadedAsync(Repo, options, TestContext.Current.CancellationToken)).Should().BeFalse();
        (await LocalGenerator.IsModelDownloadedAsync(Repo, new GeneratorOptions { CacheDirectory = _cache }, TestContext.Current.CancellationToken))
            .Should().BeTrue();

        Put("Vision-GGUF-mmproj.gguf");
        (await LocalGenerator.IsModelDownloadedAsync(Repo, options, TestContext.Current.CancellationToken)).Should().BeTrue();
    }

    [Fact]
    public void ALocalModel_TakesTheProjectorBesideIt()
    {
        var model = Path.Combine(_cache, "vision.gguf");
        File.WriteAllBytes(model, [1]);
        FluentActions.Invoking(() => ImageInput.FindBeside(model, fileName: null)).Should().Throw<ModelNotFoundException>();

        var projector = Path.Combine(_cache, "mmproj-F16.gguf");
        File.WriteAllBytes(projector, [1]);
        ImageInput.FindBeside(model, fileName: null).Should().Be(projector);
        FluentActions.Invoking(() => ImageInput.FindBeside(model, "mmproj-Q8_0.gguf")).Should().Throw<ModelNotFoundException>();
    }

    [Fact]
    public void TheServer_StartsWithTheProjector_AndIsNotSharedWithOneThatHasNone()
    {
        var with = Config(new GeneratorOptions { ResolvedImageProjector = "p.gguf" });
        var without = Config(new GeneratorOptions());

        with.MultimodalProjector.Should().Be("p.gguf");
        LlamaServerGeneratorModel.LaunchIdentity(with, callerChoseLlamaOptions: false)
            .Should().NotBe(LlamaServerGeneratorModel.LaunchIdentity(without, callerChoseLlamaOptions: false));
    }

    [Fact]
    public void AModelThatReadsNoImages_RefusesOne()
    {
        FluentActions.Invoking(() => ImageInput.ThrowIfAnyImage([ChatMessage.UserWithImage("What is this?", Image)], "m", ImageInput.NoProjector))
            .Should().Throw<ImageInputNotSupportedException>().WithMessage("*ImageInput*").Which.ModelId.Should().Be("m");
        FluentActions.Invoking(() => ImageInput.ThrowIfAnyImage([ChatMessage.User("hello")], "m", ImageInput.NoProjector)).Should().NotThrow();
    }

    [Fact]
    public async Task AnOnnxModel_IsNotLoadedForImageInput()
    {
        var load = () => LocalGenerator.GetDownloadSizeBytesAsync(
            "microsoft/Phi-4-mini-instruct-onnx", new GeneratorOptions { CacheDirectory = _cache, ImageInput = true }, TestContext.Current.CancellationToken);

        await load.Should().ThrowAsync<ModelLoadException>().WithMessage("*text only*");
    }

    private static ChatCompletionMessage Sent(ChatMessage message, bool withImages = true) =>
        LlamaServerGeneratorModel.ConvertMessages([message], withImages).Single();

    private static LlamaServerConfig Config(GeneratorOptions options) => LlamaServerGeneratorModel.BuildServerConfig(
        "model.gguf", 4096, new LlamaOptions(), LlamaServerBackend.Cpu, serverVersion: null, options, ggufMetadata: null);

    private Task<DownloadPlan> Plan(GeneratorOptions options, Hub hub)
    {
        options.CacheDirectory = Path.Combine(_cache, Guid.NewGuid().ToString("N"));
        return GeneratorModelLoader.PlanDownloadAsync(Repo, options, TestContext.Current.CancellationToken, hub);
    }

    private void Put(string file)
    {
        var path = Path.Combine(CacheManager.GetModelDirectory(_cache, Repo, "main"), file);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, [1, 2, 3]);
    }

    private sealed class Hub(params (string Path, long Size)[] files) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            Task.FromResult(request.RequestUri!.AbsolutePath.Contains("/tree/", StringComparison.Ordinal)
                ? new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(
                        "[" + string.Join(",", files.Select(f => $"{{\"type\":\"file\",\"path\":\"{f.Path}\",\"size\":{f.Size}}}")) + "]",
                        Encoding.UTF8, "application/json"),
                }
                : new HttpResponseMessage(HttpStatusCode.NotFound));
    }
}
