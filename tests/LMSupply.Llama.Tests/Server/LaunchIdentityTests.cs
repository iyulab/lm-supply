using AwesomeAssertions;
using LMSupply.Llama.Server;
using Xunit;

namespace LMSupply.Llama.Tests.Server;

/// <summary>
/// Two configurations with the same launch identity run the same server apart from what a load sizes to the host,
/// so the pool may hand one the other's server; any other difference in the arguments keeps them apart.
/// </summary>
public class LaunchIdentityTests
{
    private static LlamaServerConfig Config(int contextSize = 4096, int gpuLayers = -1, int port = 0,
        bool? flashAttention = null, string? cacheTypeV = null, int batchSize = 512)
        => new()
        {
            ModelPath = "/models/qwen.gguf",
            ContextSize = contextSize,
            GpuLayers = gpuLayers,
            Port = port,
            BatchSize = batchSize,
            FlashAttention = flashAttention,
            CacheTypeV = cacheTypeV,
        };

    [Fact]
    public void PortAndContext_DoNotChangeIt()
        => LlamaServerProcess.LaunchIdentityOf(Config(contextSize: 32_768, port: 8080))
            .Should().Be(LlamaServerProcess.LaunchIdentityOf(Config()));

    [Fact]
    public void ItLeavesOutPortAndContext_AndKeepsTheModelAndLayers()
    {
        var identity = LlamaServerProcess.LaunchIdentityOf(Config(contextSize: 32_768, gpuLayers: 20, port: 8080));

        identity.Should().NotContainAny("--port", "--ctx-size", "32768", "8080");
        identity.Should().Contain("/models/qwen.gguf").And.Contain("--n-gpu-layers 20");
    }

    [Fact]
    public void RequestedGpuLayers_ChangeIt()
        => LlamaServerProcess.LaunchIdentityOf(Config(gpuLayers: 0))
            .Should().NotBe(LlamaServerProcess.LaunchIdentityOf(Config(gpuLayers: -1)));

    [Fact]
    public void Only_KeepsJustTheNamedArgumentsAndTheirValues()
        => LlamaServerProcess.LaunchIdentityOf(Config(gpuLayers: 20) , only: ["--parallel", "--batch-size"])
            .Should().Be("--batch-size 512 --parallel 1");

    [Fact]
    public void AnOptionThatChangesTheServer_ChangesIt()
    {
        var baseline = LlamaServerProcess.LaunchIdentityOf(Config());

        LlamaServerProcess.LaunchIdentityOf(Config(flashAttention: true)).Should().NotBe(baseline);
        LlamaServerProcess.LaunchIdentityOf(Config(cacheTypeV: "q8_0")).Should().NotBe(baseline);
        LlamaServerProcess.LaunchIdentityOf(Config(batchSize: 2048)).Should().NotBe(baseline);
    }
}
