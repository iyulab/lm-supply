using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.Llama.Server;

namespace LMSupply.Decider.Tests;

/// <summary>Which llama-server build a decision model needs is read from its GGUF metadata before a server is started on it.</summary>
public sealed class VersionRequirementKeyTests
{
    [Theory]
    [InlineData(null, "llama", null)]
    [InlineData("clef", "clef", "decisions-clef")]
    [InlineData("clef", "clef2", "decisions-clef2")] // the second generation keeps the decision type; only the architecture differs
    [InlineData("nvidia-nemotron-decision", "mistral3", "decisions-nemotron")]
    public void TheKey_FollowsTheDecisionTypeAndTheArchitecture(string? decisionType, string architecture, string? key) =>
        LocalDecider.VersionRequirementKey(decisionType, architecture).Should().Be(key);

    [Fact]
    public void AServerOlderThanTheModelNeeds_IsNamedWithTheBuildToPin()
    {
        var act = () => LlamaServerVersionRequirements.Validate("b12977", "decisions-nemotron");

        var ex = act.Should().Throw<InferenceBackendVersionException>().Which;
        ex.Message.Should().Contain("b13263").And.Contain(nameof(LlamaServerUpdateOptions.PinnedVersion),
            "the latest stable release can be older than the model needs, so fetching it again does not help");
    }
}
