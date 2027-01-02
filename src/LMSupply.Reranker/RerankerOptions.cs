using LMSupply.Llama.Server;

namespace LMSupply.Reranker;

/// <summary>
/// Configuration options for the Reranker.
/// </summary>
public sealed class RerankerOptions : LMSupplyOptionsBase
{
    /// <summary>
    /// Gets or sets the model identifier.
    /// <para>Supports:</para>
    /// <list type="bullet">
    /// <item>Preset aliases: "default", "entry", "basic", "balanced", "advanced", "multilingual"</item>
    /// <item>HuggingFace model IDs: "cross-encoder/ms-marco-MiniLM-L-6-v2"</item>
    /// <item>Local file paths: "/path/to/model.onnx"</item>
    /// </list>
    /// <para>Default: "default" (ms-marco-MiniLM-L-6-v2)</para>
    /// </summary>
    public string ModelId { get; set; } = "default";

    /// <summary>
    /// Gets or sets the maximum input sequence length, in tokens, of a query and one document together.
    /// A longer input is truncated: the document is cut at its end, and the query only when it takes more than half.
    /// <para>Default: null — an ONNX model's own length (the catalog's, or for another model what its <c>config.json</c> and
    /// <c>tokenizer_config.json</c> say, 512 when they do not), a GGUF file's trained length up to 8,192.</para>
    /// </summary>
    public int? MaxSequenceLength { get; set; }

    /// <summary>
    /// Gets or sets whether to disable automatic model download.
    /// When true, throws an exception if the model is not found locally.
    /// It covers the llama-server a GGUF reranker runs on too: the server comes from the cache (or an external or pinned
    /// build), a missing one throws <see cref="LMSupply.Exceptions.ModelNotFoundException"/>, and no update check runs.
    /// The native ONNX Runtime an ONNX model runs on is process-wide and provisioned separately; to keep it off the
    /// network too, see <see cref="LMSupply.Runtime.RuntimeManager.Configure"/>.
    /// <para>Default: false</para>
    /// </summary>
    public bool DisableAutoDownload { get; set; }

    /// <summary>
    /// Gets or sets how many documents an ONNX model scores at once, counted in inputs of up to 512 tokens. Longer ones are scored
    /// fewer at a time, so that a batch takes no more memory; one that alone takes more is scored alone.
    /// Larger values are faster on an accelerator but use more memory. On the CPU only inputs of similar length are scored together.
    /// <para>Default: 32</para>
    /// </summary>
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets llama-server acquisition policy (version pinning, a pre-provisioned binary
    /// path, auto-update behavior) for GGUF model loading.
    /// If null, the process-wide default (<see cref="LlamaServerUpdateService.Instance"/>,
    /// unpinned "latest" resolution) is used. Only applies to GGUF models.
    /// </summary>
    public LlamaServerUpdateOptions? ServerUpdateOptions { get; set; }

    /// <summary>
    /// Creates a copy of these options.
    /// </summary>
    public RerankerOptions Clone() => new()
    {
        ModelId = ModelId,
        MaxSequenceLength = MaxSequenceLength,
        CacheDirectory = CacheDirectory,
        Provider = Provider,
        LogLevel = LogLevel,
        DisableAutoDownload = DisableAutoDownload,
        ThreadCount = ThreadCount,
        BatchSize = BatchSize,
        QuantizationHint = QuantizationHint,
        ServerUpdateOptions = ServerUpdateOptions
    };
}
