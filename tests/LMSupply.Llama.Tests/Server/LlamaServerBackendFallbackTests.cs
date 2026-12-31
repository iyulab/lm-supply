using System.Net;
using AwesomeAssertions;
using LMSupply.Llama.Server;
using Xunit;

namespace LMSupply.Llama.Tests.Server;

/// <summary>
/// Which build a GPU request lands on when the release does not carry the one asked for. llama.cpp drops a build
/// from its releases at times (Linux ROCm since b13469), while the Vulkan build runs the same GPU.
/// Network-free: the release listing is served by a fake handler and names builds for Windows and Linux alike.
/// </summary>
public sealed class LlamaServerBackendFallbackTests
{
    private const string Build = "b13876";

    private static readonly string[] CpuBuilds =
    [
        $"llama-{Build}-bin-win-cpu-x64.zip", $"llama-{Build}-bin-win-cpu-arm64.zip",
        $"llama-{Build}-bin-ubuntu-x64.tar.gz", $"llama-{Build}-bin-ubuntu-arm64.tar.gz"
    ];

    private static readonly string[] VulkanBuilds =
    [
        $"llama-{Build}-bin-win-vulkan-x64.zip", $"llama-{Build}-bin-win-vulkan-arm64.zip",
        $"llama-{Build}-bin-ubuntu-vulkan-x64.tar.gz", $"llama-{Build}-bin-ubuntu-vulkan-arm64.tar.gz"
    ];

    private static readonly string[] RocmBuilds =
    [
        $"llama-{Build}-bin-win-rocm-10.0-x64.zip", $"llama-{Build}-bin-win-rocm-10.0-arm64.zip",
        $"llama-{Build}-bin-ubuntu-rocm-10.0-x64.tar.gz", $"llama-{Build}-bin-ubuntu-rocm-10.0-arm64.tar.gz"
    ];

    [Theory]
    [InlineData(LlamaServerBackend.Hip)]
    [InlineData(LlamaServerBackend.Cuda12)]
    [InlineData(LlamaServerBackend.Sycl)]
    public async Task AGpuBackendWithoutABuild_TakesTheVulkanBuild(LlamaServerBackend requested)
    {
        Assert.SkipWhen(OperatingSystem.IsMacOS(), "llama.cpp ships no Vulkan build for macOS");

        var asset = await ResolveAsync(requested, [.. CpuBuilds, .. VulkanBuilds]);

        asset.Backend.Should().Be(LlamaServerBackend.Vulkan);
        asset.Name.Should().Contain("vulkan");
    }

    [Fact]
    public async Task TheBuildAskedFor_IsTakenWhenTheReleaseCarriesIt()
    {
        Assert.SkipWhen(OperatingSystem.IsMacOS(), "llama.cpp ships no ROCm build for macOS");

        // CPU and Vulkan are listed first: the order of the backends decides, not the order of the listing
        var asset = await ResolveAsync(LlamaServerBackend.Hip, [.. CpuBuilds, .. VulkanBuilds, .. RocmBuilds]);

        asset.Backend.Should().Be(LlamaServerBackend.Hip);
    }

    [Theory]
    [InlineData(LlamaServerBackend.Hip)]
    [InlineData(LlamaServerBackend.Vulkan)]
    public async Task WithoutAnyGpuBuild_TheCpuBuildIsTaken(LlamaServerBackend requested)
    {
        Assert.SkipWhen(OperatingSystem.IsMacOS(), "the listing names Windows and Linux builds only");

        var asset = await ResolveAsync(requested, CpuBuilds);

        asset.Backend.Should().Be(LlamaServerBackend.Cpu);
    }

    [Theory]
    [InlineData(LlamaServerBackend.Cpu, new[] { LlamaServerBackend.Cpu })]
    [InlineData(LlamaServerBackend.Metal, new[] { LlamaServerBackend.Metal, LlamaServerBackend.Cpu })]
    [InlineData(LlamaServerBackend.Vulkan, new[] { LlamaServerBackend.Vulkan, LlamaServerBackend.Cpu })]
    [InlineData(LlamaServerBackend.Hip, new[] { LlamaServerBackend.Hip, LlamaServerBackend.Vulkan, LlamaServerBackend.Cpu })]
    public void TheOrderTried_NamesEachBackendOnce(LlamaServerBackend requested, LlamaServerBackend[] expected)
    {
        LlamaServerDownloader.GetBackendFallbackOrder(requested).Should().Equal(expected);
    }

    private static async Task<LlamaServerAsset> ResolveAsync(LlamaServerBackend requested, string[] assets)
    {
        using var http = new HttpClient(new ReleaseHandler(assets));
        using var downloader = new LlamaServerDownloader(Path.GetTempPath(), http);

        var resolution = await downloader.ResolveAssetAsync(Build, requested, TestContext.Current.CancellationToken);

        return resolution.Asset ?? throw new InvalidOperationException(resolution.ToString());
    }

    private sealed class ReleaseHandler(string[] assets) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (!request.RequestUri!.ToString().EndsWith($"/releases/tags/{Build}", StringComparison.Ordinal))
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));

            var listed = string.Join(",", assets.Select(name =>
                $$"""{ "name": "{{name}}", "browser_download_url": "https://fake.local/{{name}}", "size": 42 }"""));
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(
                    $$"""{ "tag_name": "{{Build}}", "assets": [{{listed}}] }""", System.Text.Encoding.UTF8, "application/json")
            });
        }
    }
}
