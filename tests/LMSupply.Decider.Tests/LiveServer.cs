using LMSupply.Llama.Server;

namespace LMSupply.Decider.Tests;

/// <summary>
/// The options the live tests load a model with. Nothing is downloaded. <c>LMSUPPLY_DECIDER_SERVER</c> names the llama-server to
/// run instead of the cached one, for a model that needs a newer build than the stable one the cache holds.
/// </summary>
internal static class LiveServer
{
    internal static DeciderOptions Options()
    {
        var options = new DeciderOptions { DisableAutoDownload = true };
        if (Environment.GetEnvironmentVariable("LMSUPPLY_DECIDER_SERVER") is { Length: > 0 } server)
            options.ServerUpdateOptions = new LlamaServerUpdateOptions { ServerBinaryPath = server };
        return options;
    }
}
