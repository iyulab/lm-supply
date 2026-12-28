using LMSupply.Download;
using LMSupply.Generator.Abstractions;
using LMSupply.Hardware;
using LMSupply.Runtime;

namespace LMSupply.Generator;

/// <summary>
/// Factory class for creating local text generation models.
/// </summary>
public static class LocalGenerator
{
    /// <summary>
    /// Gets the model registry for the Generator domain.
    /// Provides access to model resolution, alias management, and model enumeration.
    /// </summary>
    public static IModelRegistry<GeneratorModelEntry> Registry => GeneratorModelRegistry.Default;

    /// <summary>
    /// Shared pool for named model management. Supports GetOrLoadAsync / UnloadAsync by model ID.
    /// </summary>
    public static GeneratorPool Pool { get; } = new(Internal.DefaultGeneratorFactory.Instance);

    /// <summary>
    /// Loads a text generator from a HuggingFace model repository or alias.
    /// </summary>
    /// <param name="modelId">
    /// One of:
    /// <list type="bullet">
    ///   <item><c>"default"</c> / <c>"auto"</c> — hardware-aware selection (see remarks).</item>
    ///   <item>A GGUF alias (<c>"gguf:gemma4-e4b"</c>, <c>"gguf:gemma4-e2b"</c>, <c>"gguf:gemma4-26b-a4b"</c>, <c>"gguf:auto"</c>, etc.).</item>
    ///   <item>An ONNX alias (<c>"phi-4-mini"</c>, <c>"entry"</c>, <c>"advanced"</c>, <c>"phi-3.5-mini"</c>).</item>
    ///   <item>A HuggingFace repo ID (e.g., <c>"microsoft/Phi-4-mini-instruct-onnx"</c>).</item>
    ///   <item>A local file path (GGUF) or directory (ONNX).</item>
    /// </list>
    /// </param>
    /// <param name="options">Model loading options.</param>
    /// <param name="progress">Progress callback for model downloading.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A text generator instance.</returns>
    /// <remarks>
    /// For <c>"default"</c> and <c>"auto"</c>, the backend and model are selected from the host:
    /// <list type="bullet">
    ///   <item>Every host → GGUF via llama.cpp: the largest model of the <c>gguf:auto</c> pool that fits the VRAM
    ///   budget, else the system RAM budget (Vulkan on AMD/Intel GPUs). The same rule as <c>"gguf:auto"</c>.</item>
    ///   <item>An explicit <see cref="ExecutionProvider.Cpu"/> selects from system RAM alone and does not probe the GPU.</item>
    ///   <item>ONNX models (Phi-4 Mini) are explicit-only: <c>"phi-4-mini"</c> or a repo id, CUDA or CPU.</item>
    /// </list>
    /// The selection is logged via <c>Trace.TraceInformation</c> with a <c>[LocalGenerator.auto]</c> prefix.
    /// </remarks>
    public static Task<IGeneratorModel> LoadAsync(
        string modelId,
        GeneratorOptions? options = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        progress = LoadProgress.Begin(progress);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);

        // A copy: a ":variant" qualifier below becomes the load's quantization hint, not the caller's.
        options = options?.Clone() ?? new GeneratorOptions();

        // User alias translation precedes ALL format detection: an alias is a name
        // substitution, so the gguf/default/path checks below must see the TARGET
        // (e.g. "my-writer" -> "gguf:advanced" must enter the GGUF path).
        if (GeneratorModelRegistry.Default.TryGetUserAliasTarget(modelId, out var userAliasTarget))
        {
            modelId = userAliasTarget!;
        }

        // Any "gguf:"-prefixed string is a GGUF domain identifier — never split on ':'.
        // IsAlias only matches registered aliases, so unregistered "gguf:phi-4-mini" would
        // fall through to SplitQualifier, producing ("gguf", "phi-4-mini") and then calling
        // GgufModelDownloader with repoId="gguf", triggering a HF 401.
        if (modelId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ||
            Gguf.GgufModelRegistry.IsAlias(modelId))
        {
            return Internal.GeneratorModelLoader.LoadAsync(modelId, options, progress, cancellationToken);
        }

        // Parse variant qualifier (e.g., "default:fp16" → modelId="default", hint="fp16")
        var (baseId, qualifier) = LMSupplyOptionsBase.SplitQualifier(modelId);
        modelId = baseId;
        options.QuantizationHint ??= qualifier;

        // "default" and "auto" both delegate to hardware-aware selection.
        if (modelId.Equals("default", StringComparison.OrdinalIgnoreCase) ||
            modelId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return LoadAutoAsync(options, progress, cancellationToken);
        }

        // Handle other standard aliases via the registry
        if (GeneratorModelRegistry.Default.TryResolve(modelId, out var resolvedModel))
        {
            modelId = resolvedModel!.ModelId;
        }

        // Check if it's a local file path (e.g., C:\models\model.gguf or /path/to/model.gguf)
        if (File.Exists(modelId))
        {
            return Internal.GeneratorModelLoader.LoadFromPathAsync(modelId, options, modelId, configBasePath: null, progress, cancellationToken);
        }

        // Check if it's a local directory path
        if (Directory.Exists(modelId))
        {
            return Internal.GeneratorModelLoader.LoadFromPathAsync(modelId, options, modelId, configBasePath: null, progress, cancellationToken);
        }

        ThrowIfRetired(modelId);
        return Internal.GeneratorModelLoader.LoadAsync(modelId, options, progress, cancellationToken);
    }

    // A name this catalog retired is not a Hugging Face repository: answer with what replaced it instead of a hub lookup.
    private static void ThrowIfRetired(string modelId)
    {
        if (!modelId.Contains('/') && GeneratorModelRegistry.Default.DescribeRetiredAlias(modelId) is { } retired)
            throw new LMSupply.Exceptions.UnknownModelException($"Model '{modelId}' not found. {retired}", modelId, retired);
    }

    /// <summary>
    /// Downloads the weights <see cref="LoadAsync"/> would load for <paramref name="modelId"/> and
    /// returns their local path — without loading the model, provisioning a runtime or starting
    /// llama-server. For installers, first-run screens and CI cache warming: a later
    /// <see cref="LoadAsync"/> with the same id and options then downloads nothing.
    /// </summary>
    /// <param name="modelId">
    /// Anything <see cref="LoadAsync"/> accepts: a user alias, a <c>gguf:</c> alias, a registry alias,
    /// <c>"default"</c>/<c>"auto"</c> (resolved with the same hardware-aware selection), a HuggingFace
    /// repo id, or a local path (returned as-is).
    /// </param>
    /// <param name="options">
    /// The options the later load will use. <see cref="LMSupplyOptionsBase.Provider"/> matters: GGUF
    /// auto-quantization picks the file from the provider's memory budget, so passing a different
    /// provider here than at load time can warm the wrong file.
    /// </param>
    /// <param name="progress">Download progress.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>The local file (GGUF) or directory (ONNX) the model will be loaded from.</returns>
    public static async Task<string> DownloadModelAsync(
        string modelId,
        GeneratorOptions? options = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        options = options?.Clone() ?? new GeneratorOptions();

        var (id, isLocal) = ResolveDownloadTarget(modelId, options);
        return isLocal
            ? id
            : await Internal.GeneratorModelLoader.DownloadAsync(id, options, progress, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Bytes <see cref="DownloadModelAsync"/> (and so the first <see cref="LoadAsync"/>) would download for the same
    /// id and options into an empty cache — the weight files that load picks on this host, at the lengths the repository
    /// lists. <c>"default"</c>/<c>"auto"</c> are the model the hardware-aware selection picks (with
    /// <see cref="GeneratorOptions.AutoSelectionGoal"/>, <see cref="GeneratorOptions.MaxContextLength"/> and a
    /// <see cref="LlamaOptions.GpuLayerCount"/> of 0 applied, as for the load), and a GGUF alias is the quantization
    /// the memory budget picks. For a consent screen that states what a first run will fetch.
    /// </summary>
    /// <remarks>
    /// Reads the repository listing (one request, cached for a day and reused by the download that follows); downloads
    /// and loads nothing. The figure is the whole download whatever the cache already holds —
    /// <see cref="IsModelDownloadedAsync"/> answers what is present. A local path downloads nothing, so it is 0. The
    /// llama-server runtime, which a first GGUF load also provisions (once per host, shared by every model), is not
    /// counted. With <see cref="GeneratorOptions.DisableAutoDownload"/> the listing comes from the cache only, as the
    /// load's choice does.
    /// </remarks>
    /// <param name="modelId">Anything <see cref="LoadAsync"/> accepts.</param>
    /// <param name="options">The options the load will use; not modified.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <exception cref="Exceptions.ModelNotFoundException">The repository does not exist, holds no GGUF, or (downloads disabled) was never listed into this cache.</exception>
    /// <exception cref="Exceptions.ModelDownloadException">The listing gives no length for a file the load picks.</exception>
    public static async Task<long> GetDownloadSizeBytesAsync(
        string modelId,
        GeneratorOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        options = options?.Clone() ?? new GeneratorOptions();

        var (id, isLocal) = ResolveDownloadTarget(modelId, options);
        if (isLocal)
            return 0;

        var plan = await Internal.GeneratorModelLoader.PlanDownloadAsync(id, options, cancellationToken).ConfigureAwait(false);
        return plan.TotalBytes;
    }

    /// <summary>
    /// What <see cref="GetDownloadSizeBytesAsync"/> would answer for a GGUF catalog model, without contacting the network — for
    /// a screen that states a size before the person has asked for anything.
    /// </summary>
    /// <remarks>
    /// The file is picked as the load picks it on this host, so when the memory budget takes a smaller quantization than the
    /// catalog's default, this is that file's length, where <see cref="Gguf.GgufModelInfo.EstimatedSizeBytes"/> is the
    /// default's. The lengths come from the repository listing this cache holds, else from the listing recorded in the package;
    /// the two methods differ when the repository changed since, or when the free memory did between the calls.
    /// </remarks>
    /// <param name="modelId">Anything <see cref="LoadAsync"/> accepts.</param>
    /// <param name="options">The options the load will use; not modified.</param>
    /// <returns>The bytes; 0 for a local path; <see langword="null"/> for a model the GGUF catalog does not list.</returns>
    public static long? EstimateDownloadSizeBytes(string modelId, GeneratorOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        options = options?.Clone() ?? new GeneratorOptions();

        var (id, isLocal) = ResolveDownloadTarget(modelId, options);
        if (isLocal)
            return 0;

        if (Internal.ModelFormatDetector.Detect(id) == Models.ModelFormat.Onnx)
            return null;

        var info = Gguf.GgufModelRegistry.Resolve(id, options.SelectionProvider, options.MaxContextLength, options.AutoSelectionGoal);
        if (info is null)
            return null;

        using var downloader = new Gguf.GgufModelDownloader(
            options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory(), hfToken: null, localFilesOnly: true);
        return downloader.EstimateRegistryDownloadBytes(info, options.SelectionProvider, options.MaxContextLength);
    }

    /// <summary>
    /// Bytes a <see cref="LoadAsync(string, GeneratorOptions?, IProgress{DownloadProgress}?, CancellationToken)"/> with the
    /// same id and options would still download now: the files of <see cref="GetDownloadSizeBytesAsync"/> that the cache
    /// does not hold at the length the repository lists. 0 when the model is cached or on local disk.
    /// </summary>
    /// <remarks>
    /// Reads the repository listing as <see cref="GetDownloadSizeBytesAsync"/> does, and the cache; downloads nothing. A
    /// partly downloaded file counts in full. llama-server and the native runtimes are not counted.
    /// </remarks>
    public static async Task<long> GetRemainingDownloadBytesAsync(
        string modelId,
        GeneratorOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        options = options?.Clone() ?? new GeneratorOptions();

        var (id, isLocal) = ResolveDownloadTarget(modelId, options);
        if (isLocal)
            return 0;

        var plan = await Internal.GeneratorModelLoader.PlanDownloadAsync(id, options, cancellationToken).ConfigureAwait(false);
        return plan.GetRemainingBytes(options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory());
    }

    /// <summary>
    /// Looks at a model id before anything is downloaded or loaded: its name, backend and licence, the download size, and
    /// whether it runs on this machine — for an id the catalog lists and for any other Hugging Face repository id, so a
    /// "use a model that is not in the list" path shows a person the same facts as a listed one and refuses a bad id before
    /// the download prompt.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The id is resolved as <see cref="LoadAsync"/> resolves it (a user alias, a catalog alias, <c>"auto"</c>, a repository
    /// id, a local path), and the download is the plan <see cref="GetDownloadSizeBytesAsync"/> makes — one repository
    /// listing (cached for a day, shared with the download that follows). A problem with the id is an answer, not an
    /// exception: <see cref="ModelProbeStatus.NotFound"/> for a repository that does not exist, <see cref="ModelProbeStatus.NoLoadableFiles"/>
    /// for one with nothing to load, and <see cref="ModelProbeStatus.Unreachable"/> — "could not check", never "does not exist" —
    /// when the Hub cannot be reached, refuses the request or, with downloads disabled, the cache lacks the listing.
    /// </para>
    /// <para>
    /// For a GGUF repository the judgement uses the file the load would pick and its size; the model's layer and head counts
    /// are not read, so the KV cache is estimated from the file size, and a mixture of experts is not recognized unless the
    /// catalog lists it. A catalog entry is judged as its own entry is by <see cref="Gguf.GgufModelRegistry.Evaluate(Gguf.GgufModelInfo, ExecutionProvider, int?)"/>.
    /// </para>
    /// </remarks>
    /// <param name="modelId">Anything <see cref="LoadAsync(string, GeneratorOptions?, IProgress{DownloadProgress}?, CancellationToken)"/> accepts.</param>
    /// <param name="options">The options the load will use; not modified.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    public static Task<ModelProbe> DescribeAsync(
        string modelId,
        GeneratorOptions? options = null,
        CancellationToken cancellationToken = default)
        => DescribeAsync(modelId, options, handler: null, cancellationToken);

    /// <summary>Test seam: the same probe over a caller-supplied transport.</summary>
    internal static async Task<ModelProbe> DescribeAsync(
        string modelId,
        GeneratorOptions? options,
        HttpMessageHandler? handler,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        options = options?.Clone() ?? new GeneratorOptions();

        var (id, isLocal) = ResolveDownloadTarget(modelId, options);
        var format = Internal.ModelFormatDetector.Detect(id);
        var backend = format == Models.ModelFormat.Onnx ? ModelBackend.Onnx : ModelBackend.Gguf;
        var registryInfo = backend == ModelBackend.Gguf && !isLocal
            ? Gguf.GgufModelRegistry.Resolve(id, options.SelectionProvider, options.MaxContextLength, options.AutoSelectionGoal)
            : null;
        var onnxInfo = backend == ModelBackend.Onnx && GeneratorModelRegistry.Default.TryResolve(id, out var entry) ? entry : null;

        if (isLocal)
            return DescribeLocal(modelId, id, backend, options);

        DownloadPlan plan;
        try
        {
            try
            {
                plan = await Internal.GeneratorModelLoader.PlanDownloadAsync(id, options, cancellationToken, handler).ConfigureAwait(false);
            }
            catch (Exceptions.ModelTooLargeException ex) when (ex.ModelId is { } tooLarge)
            {
                // Too large to load is a judgement of a model that exists, not a failure to look at it: describe its smallest file.
                using var downloader = new Gguf.GgufModelDownloader(
                    options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory(), hfToken: null, localFilesOnly: options.DisableAutoDownload, handler);
                plan = await downloader.PlanFileAsync(tooLarge, ex.FileName, cancellationToken).ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (!cancellationToken.IsCancellationRequested)
        {
            var (status, detail) = Classify(ex, options);
            if (status is null)
                throw;

            var repo = backend == ModelBackend.Gguf ? registryInfo?.RepoId ?? id : onnxInfo?.ModelId ?? id;
            return new ModelProbe
            {
                RequestedId = modelId,
                Status = status.Value,
                Detail = detail,
                // The repository is known to exist when it holds nothing loadable; name it as far as the id allows.
                Description = status == ModelProbeStatus.NoLoadableFiles ? Describe(modelId, repo, backend, registryInfo, onnxInfo) : null,
            };
        }

        Gguf.ModelSelectionCandidate? judgement = null;
        if (backend == ModelBackend.Gguf)
        {
            var info = registryInfo ?? UncatalogedGgufInfo(plan);
            judgement = Gguf.GgufModelRegistry.Evaluate(info, options.SelectionProvider, options.MaxContextLength);
        }

        return new ModelProbe
        {
            RequestedId = modelId,
            Status = ModelProbeStatus.Found,
            Description = Describe(modelId, plan.RepoId, backend, registryInfo, onnxInfo),
            DownloadBytes = plan.TotalBytes,
            Judgement = judgement,
            KnownIssues = registryInfo?.KnownIssues ?? [],
        };
    }

    private static ModelProbe DescribeLocal(string requestedId, string path, ModelBackend backend, GeneratorOptions options)
    {
        var name = Path.GetFileNameWithoutExtension(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        Gguf.ModelSelectionCandidate? judgement = null;
        if (backend == ModelBackend.Gguf && File.Exists(path))
        {
            var info = new Gguf.GgufModelInfo
            {
                RepoId = path,
                DisplayName = name,
                DefaultFile = Path.GetFileName(path),
                ChatFormat = "chatml",
                ContextLength = 0,
                License = LicenseTier.Conditional,
                EstimatedSizeBytes = CacheManager.GetContentLength(path),
                QuantizationType = QuantizationOf(path),
            };
            judgement = Gguf.GgufModelRegistry.Evaluate(info, options.SelectionProvider, options.MaxContextLength);
        }

        return new ModelProbe
        {
            RequestedId = requestedId,
            Status = ModelProbeStatus.Found,
            Description = new ModelDescription(requestedId, path, backend, name, null, null),
            Judgement = judgement,
        };
    }

    private static ModelDescription Describe(
        string requestedId, string repoId, ModelBackend backend, Gguf.GgufModelInfo? gguf, GeneratorModelEntry? onnx)
    {
        if (gguf is not null)
            return new ModelDescription(requestedId, gguf.RepoId, backend, gguf.DisplayName, gguf.LicenseName, gguf);
        if (onnx is not null)
            return new ModelDescription(requestedId, onnx.ModelId, backend, onnx.DisplayName, onnx.LicenseName, onnx);
        return new ModelDescription(requestedId, repoId, backend, OwnName(repoId), null, null);
    }

    /// <summary>The last segment of a repository id, as its own name; a GGUF repository's <c>-GGUF</c> suffix is not part of it.</summary>
    private static string OwnName(string repoIdOrPath)
    {
        var name = repoIdOrPath.TrimEnd('/').Split('/')[^1];
        return name.EndsWith("-GGUF", StringComparison.OrdinalIgnoreCase) && name.Length > 5 ? name[..^5] : name;
    }

    // A repository the catalog does not list, described by the file the load would pick: its size and quantization are all
    // the judgement has (the KV cache then falls back to a file-size estimate).
    private static Gguf.GgufModelInfo UncatalogedGgufInfo(DownloadPlan plan)
    {
        var primary = plan.Files[0].Path;
        return new Gguf.GgufModelInfo
        {
            RepoId = plan.RepoId,
            DisplayName = OwnName(plan.RepoId),
            DefaultFile = primary,
            ChatFormat = "chatml",
            ContextLength = 0,
            License = LicenseTier.Conditional,
            EstimatedSizeBytes = plan.TotalBytes,
            QuantizationType = QuantizationOf(primary),
        };
    }

    private static string? QuantizationOf(string fileName)
    {
        var match = System.Text.RegularExpressions.Regex.Match(
            Path.GetFileName(fileName),
            @"(?<![A-Za-z0-9])(I?Q[1-8](?:_[A-Z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])",
            System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.CultureInvariant,
            TimeSpan.FromSeconds(1));
        return match.Success ? match.Groups[1].Value.ToUpperInvariant() : null;
    }

    // The probe answers a problem with the id; anything else (a bad argument, a bug) stays an exception.
    private static (ModelProbeStatus? Status, string? Detail) Classify(Exception ex, GeneratorOptions options) => ex switch
    {
        Exceptions.NoLoadableFilesException => (ModelProbeStatus.NoLoadableFiles, ex.Message),
        // Downloads disabled: the cache not holding a listing says nothing about the repository.
        Exceptions.ModelNotFoundException when options.DisableAutoDownload => (ModelProbeStatus.Unreachable, ex.Message),
        Exceptions.ModelNotFoundException or UnauthorizedAccessException => (ModelProbeStatus.NotFound, ex.Message),
        Exceptions.ModelDownloadException or HttpRequestException or TaskCanceledException => (ModelProbeStatus.Unreachable, ex.Message),
        _ => (null, null),
    };

    // Mirrors LoadAsync's resolution step for step — see the comments there for why each check sits where it does.
    // Divergence here would warm (or size) a file the load never opens. Sets a ":variant" qualifier as the options'
    // quantization hint, so callers pass a copy.
    private static (string ModelId, bool IsLocal) ResolveDownloadTarget(string modelId, GeneratorOptions options)
    {
        if (GeneratorModelRegistry.Default.TryGetUserAliasTarget(modelId, out var userAliasTarget))
        {
            modelId = userAliasTarget!;
        }

        if (modelId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ||
            Gguf.GgufModelRegistry.IsAlias(modelId))
        {
            return (modelId, false);
        }

        var (baseId, qualifier) = LMSupplyOptionsBase.SplitQualifier(modelId);
        modelId = baseId;
        options.QuantizationHint ??= qualifier;

        if (modelId.Equals("default", StringComparison.OrdinalIgnoreCase) ||
            modelId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            modelId = !string.IsNullOrEmpty(options.PreferredAutoModelId)
                ? options.PreferredAutoModelId
                : SelectAutoModel(options).ModelId;
            return ResolveDownloadTarget(modelId, options);
        }

        if (GeneratorModelRegistry.Default.TryResolve(modelId, out var resolvedModel))
        {
            modelId = resolvedModel!.ModelId;
        }

        return (modelId, File.Exists(modelId) || Directory.Exists(modelId));
    }

    /// <summary>
    /// Whether <see cref="LoadAsync"/> (and <see cref="DownloadModelAsync"/>) with the same id and options
    /// would download nothing — for a consent gate that must not start a download unasked. Reads the
    /// cache only: no network, no runtime, no llama-server.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The answer follows the load's own resolution, step for step. A <c>gguf:</c> or registry alias is
    /// the file that alias loads on this host — every shard of a split model, and the registry default
    /// unless it would not fit the provider's memory budget, in which case the cached smaller
    /// quantization the load would use. Another quantization of the same repository does not count:
    /// <c>gguf:gemma4-e4b-q8_0</c> (Q8_0) is not downloaded because <c>gguf:gemma4-e4b</c>'s Q4_0
    /// file is. When the cached files alone do not settle which file the load takes (no quantization
    /// fits, so the load takes the repository's smallest), the decision is made over the repository
    /// listing cached at the last download; with no cached listing the answer is
    /// <see langword="false"/>. <c>"default"</c>/<c>"auto"</c> are the model the hardware-aware selection picks. A raw
    /// GGUF repository counts when it holds a cached GGUF (the load takes one before listing). A local
    /// path counts when it exists.
    /// </para>
    /// <para>
    /// An ONNX model counts when a completed download of its repository is in the cache: the manifest
    /// that download wrote lists files that are all present at the recorded lengths (and, for a registry
    /// model with a subfolder, that subfolder is among them). The files an ONNX load picks come from the
    /// repository listing, which this check cannot read, so a model fetched by other means reads as not
    /// downloaded.
    /// </para>
    /// <para>
    /// <see langword="false"/> means a load <em>may</em> download; <see langword="true"/> means it opens
    /// cached files only. The answer never errs toward <see langword="true"/>.
    /// </para>
    /// </remarks>
    /// <param name="modelId">Anything <see cref="LoadAsync"/> accepts.</param>
    /// <param name="options">
    /// The options the load will use. <see cref="LMSupplyOptionsBase.Provider"/> decides the memory budget
    /// that picks a GGUF file, and <see cref="LMSupplyOptionsBase.CacheDirectory"/> where to look.
    /// </param>
    /// <param name="cancellationToken">Cancels the check.</param>
    /// <exception cref="LMSupply.Exceptions.UnknownModelException">The name stands for no model, so there is nothing to download.</exception>
    public static Task<bool> IsModelDownloadedAsync(
        string modelId,
        GeneratorOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        cancellationToken.ThrowIfCancellationRequested();
        // The answer comes from the cache alone, read synchronously; the method is
        // asynchronous so it has the shape of every domain's check.
        return Task.FromResult(IsModelDownloadedCore(modelId, options?.Clone() ?? new GeneratorOptions()));
    }

    private static bool IsModelDownloadedCore(string modelId, GeneratorOptions options)
    {

        // Mirrors DownloadModelAsync's resolution — see LoadAsync for why each check sits where it does.
        if (GeneratorModelRegistry.Default.TryGetUserAliasTarget(modelId, out var userAliasTarget))
        {
            modelId = userAliasTarget!;
        }

        var cacheDir = options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();

        if (modelId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ||
            Gguf.GgufModelRegistry.IsAlias(modelId))
        {
            return IsGgufModelCached(modelId, options, cacheDir);
        }

        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(modelId);
        modelId = baseId;

        if (modelId.Equals("default", StringComparison.OrdinalIgnoreCase) ||
            modelId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            var selected = !string.IsNullOrEmpty(options.PreferredAutoModelId)
                ? options.PreferredAutoModelId
                : SelectAutoModel(options).ModelId;
            return IsModelDownloadedCore(selected, options);
        }

        GeneratorModelRegistry.Default.TryResolve(modelId, out var resolvedModel);
        if (resolvedModel is not null)
        {
            modelId = resolvedModel.ModelId;
        }

        if (File.Exists(modelId) || Directory.Exists(modelId))
        {
            return true;
        }

        ThrowIfRetired(modelId);
        return Internal.ModelFormatDetector.Detect(modelId) == Models.ModelFormat.Onnx
            ? IsOnnxModelCached(modelId, resolvedModel?.Subfolder, cacheDir)
            : IsGgufModelCached(modelId, options, cacheDir);
    }

    /// <summary>
    /// Whether <paramref name="modelId"/> loads as a GGUF model (on llama-server) rather than an ONNX one — the branch
    /// <see cref="IsModelDownloadedAsync"/> takes, step for step. <paramref name="options"/> is consumed (its quantization hint
    /// may be set), so pass a copy.
    /// </summary>
    internal static bool IsGgufTarget(string modelId, GeneratorOptions options)
    {
        if (GeneratorModelRegistry.Default.TryGetUserAliasTarget(modelId, out var userAliasTarget))
        {
            modelId = userAliasTarget!;
        }

        if (modelId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ||
            Gguf.GgufModelRegistry.IsAlias(modelId))
        {
            return true;
        }

        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(modelId);
        modelId = baseId;

        if (modelId.Equals("default", StringComparison.OrdinalIgnoreCase) ||
            modelId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            var selected = !string.IsNullOrEmpty(options.PreferredAutoModelId)
                ? options.PreferredAutoModelId
                : SelectAutoModel(options).ModelId;
            return IsGgufTarget(selected, options);
        }

        if (GeneratorModelRegistry.Default.TryResolve(modelId, out var resolvedModel))
        {
            modelId = resolvedModel!.ModelId;
        }

        if (File.Exists(modelId))
        {
            return modelId.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
        }

        if (Directory.Exists(modelId))
        {
            return false;
        }

        return Internal.ModelFormatDetector.Detect(modelId) != Models.ModelFormat.Onnx;
    }

    /// <summary>
    /// Deletes what LMSupply downloaded of <paramref name="modelId"/>'s repository from the cache, so the next load downloads
    /// it again.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The id resolves as <see cref="IsModelDownloadedAsync"/> resolves it (registry alias, <c>gguf:</c> alias, <c>"default"</c>/<c>"auto"</c>,
    /// repository id). A <c>gguf:</c> registry alias deletes the files a load of it opens on this host (every shard of a split
    /// model): several aliases share a repository (<c>gguf:gemma4-e4b</c> and <c>gguf:gemma4-e4b-q8_0</c> are two
    /// quantizations of one), and the others' files stay — the repository's private state goes with its last file
    /// (<see cref="CacheManager.DeleteModelFiles"/>). Any other id names one model per repository, and
    /// <see cref="CacheManager.DeleteModel"/> deletes this library's files of that repository. Nothing another tool put in the
    /// shared cache is deleted.
    /// </para>
    /// <para>
    /// Not deleted: a local path (the files are yours), and llama-server, which every GGUF model shares. A file a running
    /// server or session has open cannot be deleted on Windows; the delete then throws <see cref="IOException"/>.
    /// </para>
    /// </remarks>
    /// <param name="modelId">Anything <see cref="LoadAsync"/> accepts.</param>
    /// <param name="options">The options the load used (<see cref="LMSupplyOptionsBase.CacheDirectory"/> says where to delete).</param>
    /// <returns>Whether anything was deleted.</returns>
    public static bool DeleteModel(string modelId, GeneratorOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        options = options?.Clone() ?? new GeneratorOptions();
        var cacheDir = options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();

        switch (CacheTarget(modelId, options))
        {
            case (_, { } registryModel):
                using (var downloader = new Gguf.GgufModelDownloader(cacheDir, localFilesOnly: true))
                {
                    var files = downloader.PlanRegistryFiles(registryModel, options.SelectionProvider, options.MaxContextLength);
                    return CacheManager.DeleteModelFiles(cacheDir, registryModel.RepoId, files);
                }
            case ({ } repoId, null):
                return CacheManager.DeleteModel(cacheDir, repoId);
            default:
                return false;
        }
    }

    // What a load of modelId downloads into — a GGUF registry model (one of possibly several sharing its repository) or a
    // repository — or neither, for a local path or an id nothing resolves. IsModelDownloadedAsync's resolution, step for step.
    private static (string? RepoId, Gguf.GgufModelInfo? RegistryModel) CacheTarget(string modelId, GeneratorOptions options)
    {
        if (GeneratorModelRegistry.Default.TryGetUserAliasTarget(modelId, out var userAliasTarget))
        {
            modelId = userAliasTarget!;
        }

        if (modelId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ||
            Gguf.GgufModelRegistry.IsAlias(modelId))
        {
            return Gguf.GgufModelRegistry.Resolve(modelId, options.SelectionProvider, options.MaxContextLength, options.AutoSelectionGoal) is { } info
                ? (null, info)
                : (modelId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ? null : modelId, null);
        }

        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(modelId);
        modelId = baseId;

        if (modelId.Equals("default", StringComparison.OrdinalIgnoreCase) ||
            modelId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            var selected = !string.IsNullOrEmpty(options.PreferredAutoModelId)
                ? options.PreferredAutoModelId
                : SelectAutoModel(options).ModelId;
            return CacheTarget(selected, options);
        }

        if (GeneratorModelRegistry.Default.TryResolve(modelId, out var resolvedModel))
        {
            modelId = resolvedModel!.ModelId;
        }

        return (File.Exists(modelId) || Directory.Exists(modelId) ? null : modelId, null);
    }

    private static bool IsGgufModelCached(string modelId, GeneratorOptions options, string cacheDir)
    {
        using var downloader = new Gguf.GgufModelDownloader(cacheDir, localFilesOnly: true);
        var registryInfo = Gguf.GgufModelRegistry.Resolve(modelId, options.SelectionProvider, options.MaxContextLength, options.AutoSelectionGoal);
        if (registryInfo is not null)
        {
            return downloader.IsRegistryModelCached(registryInfo, options.SelectionProvider, options.MaxContextLength)
                && (!options.FindsImageProjector || downloader.IsProjectorCached(registryInfo.RepoId, options.ImageProjectorFile));
        }

        // An unregistered "gguf:" id cannot load at all; a raw repository id loads a cached GGUF first.
        Internal.GeneratorModelLoader.ThrowIfUnregisteredGgufAlias(modelId);
        return downloader.IsRepositoryModelCached(modelId)
            && (!options.FindsImageProjector || downloader.IsProjectorCached(modelId, options.ImageProjectorFile));
    }

    private static bool IsOnnxModelCached(string repoId, string? subfolder, string cacheDir)
    {
        var snapshotDir = CacheManager.FindOwnSnapshot(cacheDir, repoId) ?? CacheManager.GetModelDirectory(cacheDir, repoId);
        var manifest = DownloadManifest.Read(snapshotDir);
        if (manifest is not { Files.Count: > 0 })
            return false;

        if (subfolder is not null &&
            !manifest.Files.Any(f => f.Path.StartsWith(subfolder.TrimEnd('/') + "/", StringComparison.OrdinalIgnoreCase)))
        {
            return false;
        }

        return manifest.Files.All(f => ResumableFileDownload.IsUsableCachedFile(
            Path.Combine(snapshotDir, f.Path.Replace('/', Path.DirectorySeparatorChar)),
            f.Size > 0 ? f.Size : null,
            readOnly: true));
    }

    /// <summary>
    /// Loads a text generator from a local model path.
    /// </summary>
    /// <param name="modelPath">The path to the local model directory or GGUF file.</param>
    /// <param name="options">Model loading options.</param>
    /// <param name="progress">Optional progress reporting for the runtime a first load downloads (GenAI binaries or llama-server).</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A text generator instance.</returns>
    public static Task<IGeneratorModel> LoadFromPathAsync(
        string modelPath,
        GeneratorOptions? options = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        progress = LoadProgress.Begin(progress);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        // Support both directory (ONNX) and file (GGUF) paths
        if (!Directory.Exists(modelPath) && !File.Exists(modelPath))
        {
            throw new FileNotFoundException($"Model path not found: {modelPath}");
        }

        options = options?.Clone() ?? new GeneratorOptions();

        return Internal.GeneratorModelLoader.LoadFromPathAsync(modelPath, options, modelId: null, configBasePath: null, progress, cancellationToken);
    }

    /// <summary>
    /// Tries each model ID in <paramref name="candidates"/> in order and returns
    /// the first one that loads successfully.
    /// </summary>
    /// <param name="candidates">
    /// Ordered list of model IDs to try (aliases, repo IDs, or paths).
    /// Must contain at least one entry. Use <c>"auto"</c> as a final fallback to
    /// trigger hardware-aware selection.
    /// </param>
    /// <param name="options">Model loading options shared across all candidates.</param>
    /// <param name="onFailure">
    /// Optional callback invoked when a candidate fails.
    /// Receives the failed model ID and the exception. Useful for logging.
    /// </param>
    /// <param name="progress">Progress callback for model downloading.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>The loaded model from the first successful candidate.</returns>
    /// <exception cref="AggregateException">
    /// Thrown when all candidates fail. Inner exceptions contain per-candidate failures.
    /// </exception>
    public static async Task<IGeneratorModel> LoadWithFallbackChainAsync(
        IReadOnlyList<string> candidates,
        GeneratorOptions? options = null,
        Action<string, Exception>? onFailure = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        progress = LoadProgress.Begin(progress);
        if (candidates is null || candidates.Count == 0)
            throw new ArgumentException("At least one candidate model ID is required.", nameof(candidates));

        var failures = new List<Exception>(candidates.Count);

        foreach (var modelId in candidates)
        {
            try
            {
                return await LoadAsync(modelId, options, progress, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                failures.Add(ex);
                onFailure?.Invoke(modelId, ex);
            }
        }

        throw new AggregateException(
            $"All {candidates.Count} candidate model(s) failed to load: {string.Join(", ", candidates)}",
            failures);
    }

    /// <summary>
    /// Loads a text generator using the default model.
    /// </summary>
    /// <param name="options">Model loading options.</param>
    /// <param name="progress">Progress callback for model downloading.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A text generator instance.</returns>
    public static Task<IGeneratorModel> LoadDefaultAsync(
        GeneratorOptions? options = null,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        progress = LoadProgress.Begin(progress);
        return LoadAsync("default", options, progress, cancellationToken);
    }

    /// <summary>
    /// Auto-selects the optimal model based on hardware platform -- always GGUF (CPU, CUDA, Metal,
    /// Vulkan), sized to the VRAM/RAM budget.
    /// </summary>
    private static async Task<IGeneratorModel> LoadAutoAsync(
        GeneratorOptions options,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        // Honour caller-specified quality floor: try the preferred model before hardware selection.
        if (!string.IsNullOrEmpty(options.PreferredAutoModelId))
        {
            try
            {
                var preferred = await Internal.GeneratorModelLoader.LoadAsync(
                    options.PreferredAutoModelId, options, progress, cancellationToken)
                    .ConfigureAwait(false);

                System.Diagnostics.Trace.TraceInformation(
                    $"[LocalGenerator.auto] Preferred model loaded: {options.PreferredAutoModelId}");
                return preferred;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"[LocalGenerator.auto] Preferred model '{options.PreferredAutoModelId}' failed " +
                    $"({ex.GetType().Name}: {ex.Message}); falling back to hardware-aware selection.");
            }
        }

        var (selectedModelId, diagnostics) = SelectAutoModel(options);

        var loaded = await Internal.GeneratorModelLoader.LoadAsync(
            selectedModelId, options, progress, cancellationToken).ConfigureAwait(false);

        if (loaded is Internal.IDiagnosticsSink sink)
            sink.SetDiagnostics(diagnostics);

        return loaded;
    }

    private static SelectionDiagnostics BuildGgufDiagnostics(
        HardwareProfile profile, Gguf.ModelSelectionResult selection)
        => new()
        {
            TotalVramBytes = profile.GpuInfo.TotalMemoryBytes,
            FreeVramBytes = profile.GpuInfo.FreeMemoryBytes,
            BudgetVramBytes = selection.AvailableVramBytes,
            SafetyMargin = selection.SafetyMargin,
            SelectionReason = selection.Reason.ToString(),
            EnvOverrideApplied = VramBudget.TryGetEnvOverrideBytes(out _)
        };

    /// <summary>
    /// Hardware-aware model selection behind <c>"default"</c>/<c>"auto"</c>: the GGUF model that fits
    /// the budget, with the diagnostics a loaded model reports. Shared by
    /// <see cref="LoadAutoAsync"/> and <see cref="DownloadModelAsync"/> so warming and loading agree.
    /// Logs the selection with the <c>[LocalGenerator.auto]</c> prefix.
    /// </summary>
    internal static (string ModelId, SelectionDiagnostics Diagnostics) SelectAutoModel(GeneratorOptions options)
    {
        // The profile of the load's provider: an explicit Cpu — or GpuLayerCount = 0, which keeps every layer on the
        // CPU — selects from system memory without probing the GPU.
        var profile = HardwareProfile.For(options.SelectionProvider);
        // Sized for the load's context like "gguf:auto" (GeneratorModelLoader) — one rule for all three names.
        var selection = Gguf.GgufModelRegistry.GetAutoSelection(
            options.SelectionProvider, options.MaxContextLength, options.AutoSelectionGoal);
        // Pass the alias (e.g. "gguf:gemma4-e2b") rather than RepoId so the downstream
        // loader can re-resolve the registry entry and use its DefaultFile. Passing
        // RepoId would lose the DefaultFile and fall back to GgufFileSelector, which
        // can pick larger variants (e.g. bf16) that fit in VRAM+RAM but blow VRAM.
        var selectedModelId = !string.IsNullOrEmpty(selection.Selected.AliasName)
            ? selection.Selected.AliasName
            : selection.Selected.RepoId;
        LogGgufAutoSelection(profile, selection);
        return (selectedModelId, BuildGgufDiagnostics(profile, selection));
    }

    private static void LogGgufAutoSelection(
        HardwareProfile profile, Gguf.ModelSelectionResult selection)
    {
        const double mb = 1024.0 * 1024.0;
        var vramTotalMb = (profile.GpuInfo.TotalMemoryBytes ?? 0) / mb;
        var vramFreeMb = (profile.GpuInfo.FreeMemoryBytes ?? profile.GpuInfo.TotalMemoryBytes ?? 0) / mb;
        var budgetMb = selection.AvailableVramBytes / mb;
        var marginPct = selection.SafetyMargin * 100;

        System.Diagnostics.Trace.TraceInformation(
            $"[LocalGenerator.auto] Provider={profile.RecommendedProvider}, " +
            $"GPU={profile.GpuInfo.Vendor} {profile.GpuInfo.DeviceName ?? "n/a"}, " +
            $"VRAM total={vramTotalMb:F0}MB free={vramFreeMb:F0}MB → budget={budgetMb:F0}MB (margin={marginPct:F0}%, " +
            $"KV ctx={selection.BudgetContextLength}) → GGUF path, " +
            $"selected={selection.Selected.AliasName} ({selection.Selected.RepoId}), " +
            $"reason={selection.Reason}, goal={selection.Goal}");

        // The choice reads the total only; say when free memory is below the budget, since the load will then
        // keep part of the chosen model off the GPU.
        if (profile.GpuInfo.FreeMemoryBytes is > 0)
        {
            var freeCapMb = profile.GpuInfo.FreeMemoryBytes.Value * Hardware.VramBudget.FreeVramSafetyFactor / mb;
            if (freeCapMb < budgetMb * 0.99)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"[LocalGenerator.auto] Free VRAM ({vramFreeMb:F0}MB) is below the {budgetMb:F0}MB budget the model " +
                    $"was chosen against. Another process may be occupying GPU memory; the load places fewer layers on " +
                    $"the GPU. Set {Hardware.VramBudget.BudgetOverrideEnvVar}=<MB> to choose against a smaller budget.");
            }
        }

        // Verbose breakdown of all candidates considered
        foreach (var c in selection.Candidates)
        {
            var weightsMb = c.WeightsBytes / mb;
            var kvMb = c.KvCacheBytes / mb;
            var totalMb = c.TotalBytes / mb;
            System.Diagnostics.Trace.TraceInformation(
                $"[LocalGenerator.auto]   candidate {c.Model.AliasName,-14} " +
                $"weights={weightsMb,7:F0}MB + KV={kvMb,6:F0}MB = {totalMb,7:F0}MB " +
                $"({(c.Fits ? "fits" : "OVER BUDGET")})");
        }

        if (selection.Reason == Gguf.ModelSelectionReason.FallbackToSmallest)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[LocalGenerator.auto] WARNING: no registered model fits in {budgetMb:F0}MB budget. " +
                $"Selected smallest ({selection.Selected.AliasName}) as fallback — " +
                $"runtime may OOM or partial-offload to CPU. " +
                $"Override with explicit alias (e.g., \"phi-4-mini\") for low-VRAM hosts.");
        }
    }
}
