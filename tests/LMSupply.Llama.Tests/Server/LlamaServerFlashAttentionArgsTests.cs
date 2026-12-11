using AwesomeAssertions;
using LMSupply.Llama.Server;

namespace LMSupply.Llama.Tests.Server;

/// <summary>
/// llama-server's default is <c>--flash-attn auto</c>, so leaving the flag out for <c>false</c> would leave Flash
/// Attention to the server rather than turn it off.
/// </summary>
public class LlamaServerFlashAttentionArgsTests
{
    [Fact]
    public void True_TurnsItOn()
    {
        LlamaServerProcess.FlashAttentionArguments(true).Should().Equal("--flash-attn", "on");
    }

    [Fact]
    public void False_TurnsItOff_Explicitly()
    {
        LlamaServerProcess.FlashAttentionArguments(false).Should().Equal("--flash-attn", "off");
    }

    [Fact]
    public void Unset_LeavesItToTheServer()
    {
        LlamaServerProcess.FlashAttentionArguments(null).Should().BeEmpty();
    }
}
