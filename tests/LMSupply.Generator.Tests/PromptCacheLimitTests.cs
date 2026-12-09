using AwesomeAssertions;
using LMSupply.Generator.Internal.Llama;
using LMSupply.Llama.Server;

namespace LMSupply.Generator.Tests;

public class PromptCacheLimitTests
{
    private const long GiB = 1024L * 1024 * 1024;

    [Theory]
    [InlineData(8, 1024)]
    [InlineData(16, 2048)]
    [InlineData(32, 4096)]
    [InlineData(64, 8192)]
    [InlineData(256, 8192)]
    public void Default_IsAnEighthOfSystemMemory_UpToTheServersOwnDefault(int memoryGiB, int expected) =>
        LlamaServerGeneratorModel.ResolvePromptCacheLimit(null, [], null, memoryGiB * GiB).Should().Be(expected);

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(12000)]
    public void RequestedLimit_IsUsedAsGiven_OverTheEnvironment(int requested) =>
        LlamaServerGeneratorModel.ResolvePromptCacheLimit(requested, [], "512", 16 * GiB).Should().Be(requested);

    [Fact]
    public void EnvironmentLimit_IsNotOverriddenByTheDefault() =>
        LlamaServerGeneratorModel.ResolvePromptCacheLimit(null, [], "0", 16 * GiB).Should().BeNull();

    [Theory]
    [InlineData("--cache-ram", "0")]
    [InlineData("-cram", "0")]
    [InlineData("--cache-ram 0", "--verbose")]
    public void RawArgument_WinsOverTheOption(string first, string second) =>
        LlamaServerGeneratorModel.ResolvePromptCacheLimit(4096, [first, second], null, 16 * GiB).Should().BeNull();

    [Fact]
    public void OtherRawArguments_LeaveTheLimitInPlace() =>
        LlamaServerGeneratorModel.ResolvePromptCacheLimit(4096, ["--verbose", "--cache-reuse", "256"], null, 16 * GiB)
            .Should().Be(4096);

    [Fact]
    public void Option_ReachesTheServerConfiguration_WithoutLlamaOptions()
    {
        var options = new TextGeneratorBuilder().WithPromptCacheLimit(0).BuildLocalGeneratorOptions();

        options.LlamaOptions.Should().BeNull();
        LlamaServerGeneratorModel.BuildServerConfig(
                "model.gguf", 4096, new LlamaOptions(), LlamaServerBackend.Cpu, "b11371", options, ggufMetadata: null)
            .PromptCacheLimitMiB.Should().Be(0);
    }

    [Fact]
    public void LimitBelowMinusOne_IsRefused()
    {
        var act = () => new GeneratorOptions { PromptCacheLimitMiB = -2 };
        act.Should().Throw<ArgumentOutOfRangeException>();
    }
}
