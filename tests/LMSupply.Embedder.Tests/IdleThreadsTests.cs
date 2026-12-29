using System.Diagnostics;
using AwesomeAssertions;
using Xunit;

namespace LMSupply.Embedder.Tests;

/// <summary>
/// After a CPU call returns, the session's worker threads sleep. ONNX Runtime's own default keeps them busy-waiting, which held
/// about thirteen cores of a 24-core machine between two short calls.
/// </summary>
public sealed class IdleThreadsTests
{
    [Fact]
    [Trait("Category", "Integration")]
    public async Task AfterACall_WithoutThreadCount_TheCoresAreIdle()
    {
        await using var model = await LocalEmbedder.LoadAsync("sentence-transformers/all-MiniLM-L6-v2",
            new EmbedderOptions { Provider = ExecutionProvider.Cpu }, cancellationToken: TestContext.Current.CancellationToken);
        await model.EmbedAsync("warm up", TestContext.Current.CancellationToken);

        // Other tests of the process use the CPU too, so the quietest of several windows counts: spinning threads leave none quiet.
        var window = TimeSpan.FromMilliseconds(100);
        var quietest = TimeSpan.MaxValue;
        for (var i = 0; i < 10; i++)
        {
            await model.EmbedAsync("How long is the storage period?", TestContext.Current.CancellationToken);
            var before = Process.GetCurrentProcess().TotalProcessorTime;
            await Task.Delay(window, TestContext.Current.CancellationToken);
            var used = Process.GetCurrentProcess().TotalProcessorTime - before;
            if (used < quietest) quietest = used;
        }

        quietest.Should().BeLessThan(window, "less than one core is busy once the call has returned");
    }
}
