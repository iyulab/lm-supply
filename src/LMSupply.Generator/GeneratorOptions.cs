using LMSupply.Llama.Server;

namespace LMSupply.Generator;

/// <summary>
/// Configuration options for loading a generator model.
/// </summary>
public sealed class GeneratorOptions : LMSupplyOptionsBase
{
    /// <summary>
    /// Gets or sets the chat format to use.
    /// If null, the format is auto-detected from the model name.
    /// </summary>
    public string? ChatFormat { get; set; }

    /// <summary>
    /// Gets or sets the context length to load the model with. If null, a GGUF model (llama-server) is loaded with its
    /// trained length (GGUF <c>context_length</c>; 4,096 when the file does not say) up to 32,768, bounded by the memory
    /// that holds the KV cache — VRAM on a GPU backend, half of system RAM on the CPU backend, never below 4,096. The
    /// length actually loaded is <see cref="Abstractions.IGeneratorModel.MaxContextLength"/>. Model auto-selection and
    /// quantization choice before download still size for 4,096 when this is null.
    /// </summary>
    public int? MaxContextLength { get; set; }

    /// <summary>
    /// Gets or sets the maximum number of concurrent generation requests.
    /// Used to prevent resource exhaustion during high load.
    /// Defaults to 1 (sequential processing) for stability.
    /// </summary>
    public int MaxConcurrentRequests { get; set; } = 1;

    /// <summary>
    /// Gets or sets how much system memory, in MiB, llama-server may use to keep earlier prompts so that a request
    /// continuing one of them does not process it again. 0 turns the cache off, which suits a host whose requests are
    /// unrelated to each other; -1 removes the limit.
    /// If null, the limit is an eighth of system memory, at most 8,192 (llama-server's own default), unless the process
    /// environment sets <c>LLAMA_ARG_CACHE_RAM</c>, which is then left to decide.
    /// <c>--cache-ram</c> in <see cref="LMSupply.Generator.LlamaOptions.AdditionalArgs"/> wins over both.
    /// A server already running for the same model and context is shared and keeps the limit it started with.
    /// Only applies to GGUF models.
    /// </summary>
    public int? PromptCacheLimitMiB
    {
        get;
        set
        {
            if (value is { } limit)
                ArgumentOutOfRangeException.ThrowIfLessThan(limit, -1);
            field = value;
        }
    }

    /// <summary>
    /// Gets or sets advanced options for GGUF model loading via llama-server.
    /// If null, optimal settings are automatically determined based on hardware.
    /// Only applies to GGUF models (gguf:* aliases or .gguf files).
    /// </summary>
    public LlamaOptions? LlamaOptions { get; set; }

    /// <summary>
    /// Gets or sets whether the model is loaded to read images. When true, the image projector (<c>mmproj</c>) of the model's
    /// repository is downloaded with it and given to llama-server, so a message may carry images
    /// (<see cref="Models.ChatMessage.UserWithImage"/>, or <c>DataContent</c> through the chat client); for a local file, the
    /// projector beside it is used. A model that has none throws <see cref="LMSupply.Exceptions.ModelNotFoundException"/>, and
    /// a model loaded without a projector refuses an image with <see cref="LMSupply.Exceptions.ImageInputNotSupportedException"/>.
    /// Download sizes and the "is it downloaded" answer count the projector. <see cref="LlamaOptions.MultimodalProjector"/>,
    /// when set, is used instead and nothing extra is downloaded. Only GGUF models read images.
    /// <para>Default: false</para>
    /// </summary>
    public bool ImageInput { get; set; }

    /// <summary>
    /// Gets or sets which projector file of the repository <see cref="ImageInput"/> uses, by file name
    /// (<c>mmproj-Q8_0.gguf</c>). Null takes the 16-bit one, else the 8-bit one, else the smallest.
    /// </summary>
    public string? ImageProjectorFile { get; set; }

    /// <summary>The projector file a load found for <see cref="ImageInput"/>.</summary>
    internal string? ResolvedImageProjector { get; set; }

    /// <summary>Whether a load looks for the projector itself: images are asked for and the caller gave no path.</summary>
    internal bool FindsImageProjector => ImageInput && string.IsNullOrEmpty(LlamaOptions?.MultimodalProjector);

    /// <summary>
    /// When loading with <c>"auto"</c> or <c>"default"</c>, specifies a preferred model ID to try
    /// before hardware-aware auto-selection. Acts as a quality floor: if the preferred model loads
    /// successfully it is returned; if it fails (unavailable, download error, etc.) auto-selection
    /// falls back to hardware-aware selection with a trace warning.
    /// <para>
    /// Accepts the same model ID formats as <see cref="LocalGenerator.LoadAsync"/>
    /// (e.g., <c>"gguf:phi-4-mini"</c>, <c>"gguf:qwen2.5-7b"</c>, a HuggingFace repo ID,
    /// or a local path).
    /// </para>
    /// <para>Default: null (standard hardware-aware selection).</para>
    /// </summary>
    public string? PreferredAutoModelId { get; set; }

    /// <summary>
    /// What <c>"default"</c>, <c>"auto"</c> and <c>"gguf:auto"</c> choose when no candidate fits the VRAM budget:
    /// <see cref="AutoSelectionGoal.Quality"/> (default) takes the largest model the system RAM budget holds,
    /// <see cref="AutoSelectionGoal.Responsive"/> the smallest. A host whose GPU holds a candidate gets the largest
    /// that fits under either of those goals; <see cref="AutoSelectionGoal.QuickStart"/> takes the smallest download
    /// that fits, GPU or not.
    /// </summary>
    public AutoSelectionGoal AutoSelectionGoal { get; set; } = AutoSelectionGoal.Quality;

    /// <summary>
    /// The provider a GGUF model and quantization are chosen for: <see cref="ExecutionProvider.Cpu"/> when
    /// <see cref="LlamaOptions.GpuLayerCount"/> is 0 (no layer goes to the GPU, so the choice is sized against system
    /// memory), otherwise <see cref="LMSupplyOptionsBase.Provider"/>.
    /// </summary>
    internal ExecutionProvider SelectionProvider
        => LlamaOptions?.GpuLayerCount == 0 ? ExecutionProvider.Cpu : Provider;

    /// <summary>
    /// Gets or sets llama-server acquisition policy (version pinning, a pre-provisioned binary
    /// path, auto-update behavior) for GGUF model loading.
    /// If null, the process-wide default (<see cref="LlamaServerUpdateService.Instance"/>,
    /// unpinned "latest" resolution) is used. Only applies to GGUF models.
    /// </summary>
    public LlamaServerUpdateOptions? ServerUpdateOptions { get; set; }

    /// <summary>
    /// Gets or sets whether to disable automatic model download.
    /// When true, loading uses only the local cache and throws <see cref="LMSupply.Exceptions.ModelNotFoundException"/>
    /// if a model file is not there, writing nothing to the cache.
    /// It covers the llama-server a GGUF model runs on too: the server comes from the cache (or an external or pinned
    /// build), a missing one throws <see cref="LMSupply.Exceptions.ModelNotFoundException"/>, and no update check runs.
    /// The native ONNX Runtime an ONNX model runs on is process-wide and provisioned separately; to keep it off the
    /// network too, see <see cref="LMSupply.Runtime.RuntimeManager.Configure"/>.
    /// <para>Default: false</para>
    /// </summary>
    public bool DisableAutoDownload { get; set; }

    /// <summary>
    /// A copy with every option carried over (<see cref="LlamaOptions"/> and <see cref="ServerUpdateOptions"/>
    /// are shared, not copied). Load paths that need to adjust one option — a factory applying its default
    /// provider — copy first so the caller's instance is left alone and no option is dropped on the way.
    /// </summary>
    public GeneratorOptions Clone() => new()
    {
        CacheDirectory = CacheDirectory,
        Provider = Provider,
        ThreadCount = ThreadCount,
        LogLevel = LogLevel,
        QuantizationHint = QuantizationHint,
        ChatFormat = ChatFormat,
        MaxContextLength = MaxContextLength,
        MaxConcurrentRequests = MaxConcurrentRequests,
        PromptCacheLimitMiB = PromptCacheLimitMiB,
        LlamaOptions = LlamaOptions,
        ImageInput = ImageInput,
        ImageProjectorFile = ImageProjectorFile,
        ResolvedImageProjector = ResolvedImageProjector,
        PreferredAutoModelId = PreferredAutoModelId,
        AutoSelectionGoal = AutoSelectionGoal,
        ServerUpdateOptions = ServerUpdateOptions,
        DisableAutoDownload = DisableAutoDownload
    };
}
