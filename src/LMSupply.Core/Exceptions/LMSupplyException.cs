namespace LMSupply.Exceptions;

/// <summary>
/// Base exception for all LMSupply errors.
/// </summary>
public class LMSupplyException : Exception
{
    /// <summary>
    /// Initializes a new instance of the <see cref="LMSupplyException"/> class.
    /// </summary>
    public LMSupplyException()
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LMSupplyException"/> class with a specified error message.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    public LMSupplyException(string message) : base(message)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="LMSupplyException"/> class with a specified error message
    /// and a reference to the inner exception.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public LMSupplyException(string message, Exception innerException) : base(message, innerException)
    {
    }
}

/// <summary>
/// Exception thrown when a requested model is not found.
/// </summary>
public class ModelNotFoundException : LMSupplyException
{
    /// <summary>
    /// Gets the model identifier that was not found.
    /// </summary>
    public string? ModelId { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelNotFoundException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier that was not found.</param>
    public ModelNotFoundException(string message, string? modelId = null) : base(message)
    {
        ModelId = modelId;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelNotFoundException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier that was not found.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public ModelNotFoundException(string message, string? modelId, Exception innerException)
        : base(message, innerException)
    {
        ModelId = modelId;
    }
}

/// <summary>
/// Exception thrown when a name stands for no model: the catalog does not have it (or retired it), and it is neither a
/// repository id nor an existing local file. A download cannot help; the name has to change. A model the catalog does
/// have, but the cache does not, or a local model file that is missing, is a plain <see cref="ModelNotFoundException"/>.
/// </summary>
public partial class UnknownModelException : ModelNotFoundException
{
    /// <summary>
    /// Gets the name to use instead, when the catalog retired this one and a single name took its place; otherwise
    /// <see langword="null"/>. It loads as it is.
    /// </summary>
    public string? Replacement { get; }

    /// <summary>
    /// Gets the sentence that says what replaced the name, when the catalog retired it; otherwise <see langword="null"/>.
    /// </summary>
    public string? RetirementNote { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="UnknownModelException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The name that stands for no model.</param>
    /// <param name="retirementNote">The sentence that says what replaced the name, when it was retired: «it is now 'name'».</param>
    public UnknownModelException(string message, string? modelId = null, string? retirementNote = null) : base(message, modelId)
    {
        RetirementNote = retirementNote;
        Replacement = retirementNote is not null && SuccessorName().Match(retirementNote) is { Success: true } match ? match.Groups[1].Value : null;
    }

    // The registries write every note themselves, so its form is ours.
    [System.Text.RegularExpressions.GeneratedRegex(@"\bit is now (?:the voice )?'([^']+)'")]
    private static partial System.Text.RegularExpressions.Regex SuccessorName();
}

/// <summary>
/// Exception thrown when model loading fails (e.g., ONNX session creation error).
/// </summary>
public class ModelLoadException : LMSupplyException
{
    /// <summary>
    /// Gets the model identifier that failed to load.
    /// </summary>
    public string? ModelId { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelLoadException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier that failed to load.</param>
    public ModelLoadException(string message, string? modelId = null) : base(message)
    {
        ModelId = modelId;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelLoadException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier that failed to load.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public ModelLoadException(string message, string? modelId, Exception innerException)
        : base(message, innerException)
    {
        ModelId = modelId;
    }
}

/// <summary>
/// Exception thrown when model download fails.
/// </summary>
public class ModelDownloadException : LMSupplyException
{
    /// <summary>
    /// Gets the model identifier for which download failed.
    /// </summary>
    public string? ModelId { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelDownloadException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier for which download failed.</param>
    public ModelDownloadException(string message, string? modelId = null) : base(message)
    {
        ModelId = modelId;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelDownloadException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier for which download failed.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public ModelDownloadException(string message, string? modelId, Exception innerException)
        : base(message, innerException)
    {
        ModelId = modelId;
    }
}

/// <summary>
/// Exception thrown when a model file is not in the local cache and the model host could not be reached at all — no
/// connection, name resolution, proxy or TLS failure, or a timeout — as opposed to a host that answered (a missing file,
/// a refused request). Retrying on the same network is unlikely to help; pointing <c>HF_ENDPOINT</c> at a reachable
/// mirror, or caching the model on a machine that can reach the host, does.
/// </summary>
public class ModelHostUnreachableException : ModelDownloadException
{
    /// <summary>Gets the host name the download went to (the Hub base URL's host, <c>HF_ENDPOINT</c> when set).</summary>
    public string Host { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelHostUnreachableException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier for which download failed.</param>
    /// <param name="host">The host name that could not be reached.</param>
    /// <param name="innerException">The network failure.</param>
    public ModelHostUnreachableException(string message, string? modelId, string host, Exception innerException)
        : base(message, modelId, innerException)
    {
        Host = host;
    }
}

/// <summary>
/// Exception thrown when a model file cannot be downloaded because the disk it would be written to is, or would become,
/// full. It is thrown before any byte is written when the free space is known to be short, and instead of a retry when a
/// write fails for want of room. A partial file of an earlier attempt is kept as the resume point: free space and call again.
/// </summary>
public class InsufficientDiskSpaceException : ModelDownloadException
{
    /// <summary>Gets the path of the file that was to be written.</summary>
    public string Path { get; }

    /// <summary>Gets how many more bytes the file needs, or null when that is not known.</summary>
    public long? RequiredBytes { get; }

    /// <summary>Gets how many bytes the volume had free, or null when that could not be told.</summary>
    public long? AvailableBytes { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InsufficientDiskSpaceException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="modelId">The model identifier for which download failed.</param>
    /// <param name="path">The path of the file that was to be written.</param>
    /// <param name="requiredBytes">How many more bytes the file needs, when known.</param>
    /// <param name="availableBytes">How many bytes the volume had free, when known.</param>
    /// <param name="innerException">The failed write, when the disk filled during one.</param>
    public InsufficientDiskSpaceException(string message, string? modelId, string path, long? requiredBytes, long? availableBytes, Exception? innerException = null)
        : base(message, modelId, innerException!)
    {
        Path = path;
        RequiredBytes = requiredBytes;
        AvailableBytes = availableBytes;
    }
}

/// <summary>
/// Exception thrown when model inference fails.
/// </summary>
public class InferenceException : LMSupplyException
{
    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    public InferenceException(string message) : base(message)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the error.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public InferenceException(string message, Exception innerException) : base(message, innerException)
    {
    }
}

/// <summary>
/// Exception thrown when input is longer than the limit the model was loaded with: its context window, or for an
/// embedding or rerank input the batch the input has to fit in.
/// </summary>
public class ContextLengthExceededException : InferenceException
{
    /// <summary>
    /// Gets the number of tokens in the input (if known).
    /// </summary>
    public int? TokenCount { get; }

    /// <summary>
    /// Gets the limit, in tokens, the input exceeded: the context the model was loaded with, which can be smaller than the
    /// longest context the model supports.
    /// </summary>
    public int MaxContextLength { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ContextLengthExceededException"/> class.
    /// </summary>
    /// <param name="tokenCount">The number of tokens in the input (null if unknown).</param>
    /// <param name="maxContextLength">The limit, in tokens, the input exceeded.</param>
    public ContextLengthExceededException(int? tokenCount, int maxContextLength)
        : base(FormatMessage(tokenCount, maxContextLength))
    {
        TokenCount = tokenCount;
        MaxContextLength = maxContextLength;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ContextLengthExceededException"/> class.
    /// </summary>
    /// <param name="tokenCount">The number of tokens in the input (null if unknown).</param>
    /// <param name="maxContextLength">The limit, in tokens, the input exceeded.</param>
    /// <param name="innerException">The exception that is the cause of the current exception.</param>
    public ContextLengthExceededException(int? tokenCount, int maxContextLength, Exception innerException)
        : base(FormatMessage(tokenCount, maxContextLength), innerException)
    {
        TokenCount = tokenCount;
        MaxContextLength = maxContextLength;
    }

    private static string FormatMessage(int? tokenCount, int maxContextLength) =>
        tokenCount.HasValue
            ? $"Input length ({tokenCount.Value} tokens) exceeds the limit of {maxContextLength} tokens this model was loaded with. Reduce the input, or load the model with a larger context size if it supports one."
            : $"Input exceeds the limit of {maxContextLength} tokens this model was loaded with. Reduce the input, or load the model with a larger context size if it supports one.";
}

/// <summary>
/// Exception thrown when inference does not complete within the allotted time. A cold GPU
/// provider kernel initialization is the most common cause -- ONNX Runtime's
/// <c>RunOptions.Terminate</c> is only checked between operators, so it cannot preempt a hang
/// inside a single kernel, and the underlying native call keeps running on its own thread even
/// after this exception reaches the caller.
/// </summary>
public class InferenceTimeoutException : InferenceException
{
    /// <summary>
    /// Gets the timeout that was exceeded.
    /// </summary>
    public TimeSpan Timeout { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceTimeoutException"/> class.
    /// </summary>
    /// <param name="timeout">The timeout that was exceeded.</param>
    public InferenceTimeoutException(TimeSpan timeout)
        : base(
            $"Inference did not complete within {timeout.TotalSeconds:F0}s. This is often caused by " +
            "a cold GPU execution provider kernel initialization hang, which cannot " +
            "be cancelled cooperatively -- try ExecutionProvider.Cpu, or retry (a warmed-up GPU " +
            "session usually does not reproduce the hang).")
    {
        Timeout = timeout;
    }
}

/// <summary>
/// Exception thrown when an inference backend (e.g. llama-server) returns a non-success HTTP
/// response that no more specific exception type recognizes. Carries the raw status code and
/// response body so callers can see what the backend itself reported instead of a generic
/// HTTP status message.
/// </summary>
/// <remarks>
/// When llama-server reports that it could not compute (<c>Compute error.</c>, most often because another process took the
/// device's memory), the next request on the same model starts a new server, as after
/// <see cref="InferenceBackendExitedException"/>.
/// </remarks>
public class InferenceBackendException : InferenceException
{
    /// <summary>
    /// Gets the HTTP status code returned by the backend.
    /// </summary>
    public System.Net.HttpStatusCode StatusCode { get; }

    /// <summary>
    /// Gets the raw response body returned by the backend, if any.
    /// </summary>
    public string ResponseBody { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceBackendException"/> class.
    /// </summary>
    /// <param name="statusCode">The HTTP status code returned by the backend.</param>
    /// <param name="responseBody">The raw response body returned by the backend, if any.</param>
    public InferenceBackendException(System.Net.HttpStatusCode statusCode, string responseBody)
        : base(FormatMessage(statusCode, responseBody))
    {
        StatusCode = statusCode;
        ResponseBody = responseBody;
    }

    private static string FormatMessage(System.Net.HttpStatusCode statusCode, string responseBody) =>
        string.IsNullOrEmpty(responseBody)
            ? $"Inference backend returned {(int)statusCode} ({statusCode}) with an empty response body."
            : $"Inference backend returned {(int)statusCode} ({statusCode}): {responseBody}";
}

/// <summary>
/// Exception thrown when a request fails because the inference backend process (e.g. llama-server) exited while
/// serving it — a crash, a kill (the kernel's out-of-memory killer, another process reclaiming the GPU), or a shutdown.
/// Without it the caller sees only the transport failure ("connection refused", "the response ended prematurely"),
/// which does not say the server is gone. The exit code and the server's last output say why.
/// </summary>
/// <remarks>The next request on the same model may succeed: a generator replaces a dead server on its next call.</remarks>
public class InferenceBackendExitedException : InferenceException
{
    /// <summary>The backend process's exit code, or <see langword="null"/> when it could not be read.</summary>
    public int? ExitCode { get; }

    /// <summary>The last lines the backend wrote before it exited, oldest first; empty when it wrote none.</summary>
    public string RecentLog { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceBackendExitedException"/> class.
    /// </summary>
    /// <param name="exitCode">The backend process's exit code, or null when unknown.</param>
    /// <param name="recentLog">The backend's last output lines.</param>
    /// <param name="innerException">The transport failure the request saw.</param>
    public InferenceBackendExitedException(int? exitCode, string recentLog, Exception innerException)
        : base(FormatMessage(exitCode, recentLog), innerException)
    {
        ExitCode = exitCode;
        RecentLog = recentLog ?? string.Empty;
    }

    private static string FormatMessage(int? exitCode, string? recentLog)
    {
        var code = exitCode?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "unknown";
        var lines = (recentLog ?? string.Empty)
            .Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var tail = lines.Length == 0
            ? " It wrote no output."
            : $" Its last output:{Environment.NewLine}{string.Join(Environment.NewLine, lines.TakeLast(20))}";
        return $"The inference backend process exited (exit code {code}) while serving the request.{tail}";
    }
}

/// <summary>
/// Where the start of an inference backend process (e.g. llama-server) failed.
/// </summary>
public enum InferenceBackendStartStage
{
    /// <summary>The process was never created: the binary is missing, not executable, or cannot be loaded. There is no exit code or output.</summary>
    NotLaunched,

    /// <summary>The process ran and refused its command line (an unknown or invalid argument) before it served anything.</summary>
    RejectedCommandLine,

    /// <summary>The process ran and exited before it reported ready; <see cref="InferenceBackendStartException.ExitCode"/> holds its exit code.</summary>
    ExitedBeforeReady,

    /// <summary>
    /// Windows refused to run the program or a library it loads: Smart App Control or another application-control policy does
    /// not trust the file. <see cref="InferenceBackendStartException.ExitCode"/> holds the status when the process was created and
    /// ended that way, and is <see langword="null"/> when it was never created. The refusal can be momentary, so one more attempt
    /// is reasonable; after that a person has to allow the files.
    /// </summary>
    RefusedByPolicy,

    /// <summary>The process kept running but showed no activity for the stall limit.</summary>
    Stalled,

    /// <summary>The process kept showing activity but did not become ready within the absolute startup limit.</summary>
    TimedOut,

    /// <summary>
    /// Windows created the process and ended it because a library it needs was not found (exit code <c>-1073741515</c>,
    /// <c>0xC0000135</c>). On a new installation this is usually the Visual C++ Redistributable, which a person has to install,
    /// or the application has to ship its files in its own folder. Another attempt ends the same way.
    /// </summary>
    MissingRuntime,
}

/// <summary>
/// Exception thrown when an inference backend process (e.g. llama-server) fails to start. <see cref="Stage"/> says where it
/// failed, <see cref="ExitCode"/> and <see cref="StartupLog"/> say why, so a host can report the failure without matching
/// message text.
/// </summary>
/// <remarks>A request to a backend that started and later exited is reported as <see cref="InferenceBackendExitedException"/> instead.</remarks>
public class InferenceBackendStartException : ModelLoadException
{
    /// <summary>Where the start failed.</summary>
    public InferenceBackendStartStage Stage { get; }

    /// <summary>The process's exit code when it exited before it was ready; otherwise <see langword="null"/>.</summary>
    public int? ExitCode { get; }

    /// <summary>What the process wrote while it was starting, oldest first; empty when it wrote nothing or never ran.</summary>
    public string StartupLog { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceBackendStartException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="stage">Where the start failed.</param>
    /// <param name="exitCode">The exit code, when the process exited before it was ready.</param>
    /// <param name="startupLog">What the process wrote while it was starting.</param>
    /// <param name="modelId">The model the backend was started for, when known.</param>
    /// <param name="innerException">The underlying failure, when there was one.</param>
    public InferenceBackendStartException(
        string message,
        InferenceBackendStartStage stage,
        int? exitCode = null,
        string? startupLog = null,
        string? modelId = null,
        Exception? innerException = null)
        : base(message, modelId, innerException!)
    {
        Stage = stage;
        ExitCode = exitCode;
        StartupLog = startupLog ?? string.Empty;
    }
}

/// <summary>
/// Exception thrown when the inference backend available is older than may be used: older than a model needs (for example a
/// llama-server build without support for the model's chat format), or below the oldest build no published security advisory
/// affects, when that build may neither be run nor replaced by a newer one. <see cref="MinimumVersion"/> and
/// <see cref="ActualVersion"/> say how far; the message says which of the two it is and what to do.
/// </summary>
public class InferenceBackendVersionException : ModelLoadException
{
    /// <summary>The backend version found, as the backend reports it (for example <c>b7898</c>).</summary>
    public string? ActualVersion { get; }

    /// <summary>The oldest backend version that may be used: the one the model works with, or the security floor (for example <c>b8146</c>).</summary>
    public string MinimumVersion { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceBackendVersionException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="actualVersion">The backend version found.</param>
    /// <param name="minimumVersion">The oldest backend version that may be used.</param>
    /// <param name="modelId">The model, when known.</param>
    public InferenceBackendVersionException(string message, string? actualVersion, string minimumVersion, string? modelId = null)
        : base(message, modelId)
    {
        ActualVersion = actualVersion;
        MinimumVersion = minimumVersion;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="InferenceBackendVersionException"/> class with the failure that kept a newer
    /// version from being used.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="actualVersion">The backend version found.</param>
    /// <param name="minimumVersion">The oldest backend version that may run.</param>
    /// <param name="modelId">The model, when known.</param>
    /// <param name="innerException">Why a newer version could not be acquired in its place.</param>
    public InferenceBackendVersionException(
        string message, string? actualVersion, string minimumVersion, string? modelId, Exception innerException)
        : base(message, modelId, innerException)
    {
        ActualVersion = actualVersion;
        MinimumVersion = minimumVersion;
    }
}

/// <summary>
/// Exception thrown when a model is loaded on a GPU the caller pinned and the GPU's free memory leaves room for only an
/// unusably small context. <see cref="AvailableContextLength"/> and <see cref="RequestedContextLength"/> say how far
/// short it is; <see cref="Backend"/> names the GPU backend. Loading on the CPU, or freeing GPU memory, avoids it.
/// </summary>
public class InsufficientGpuMemoryException : ModelLoadException
{
    /// <summary>The context length, in tokens, the caller asked for.</summary>
    public int RequestedContextLength { get; }

    /// <summary>The context length, in tokens, the GPU's free memory leaves room for.</summary>
    public int AvailableContextLength { get; }

    /// <summary>The GPU backend the model was to be loaded on (for example <c>Cuda12</c> or <c>Vulkan</c>).</summary>
    public string Backend { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="InsufficientGpuMemoryException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="requestedContextLength">The context length asked for.</param>
    /// <param name="availableContextLength">The context length the GPU leaves room for.</param>
    /// <param name="backend">The GPU backend.</param>
    /// <param name="modelId">The model, when known.</param>
    public InsufficientGpuMemoryException(string message, int requestedContextLength, int availableContextLength, string backend, string? modelId = null)
        : base(message, modelId)
    {
        RequestedContextLength = requestedContextLength;
        AvailableContextLength = availableContextLength;
        Backend = backend;
    }
}

/// <summary>
/// Exception thrown when a request is refused because the process's managed memory is over the budget a memory-aware
/// generator was given. <see cref="UsedBytes"/> and <see cref="LimitBytes"/> say by how much.
/// </summary>
public class MemoryBudgetExceededException : InferenceException
{
    /// <summary>The managed memory in use when the request was refused, in bytes.</summary>
    public long UsedBytes { get; }

    /// <summary>The memory budget, in bytes.</summary>
    public long LimitBytes { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="MemoryBudgetExceededException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="usedBytes">The managed memory in use.</param>
    /// <param name="limitBytes">The memory budget.</param>
    public MemoryBudgetExceededException(string message, long usedBytes, long limitBytes)
        : base(message)
    {
        UsedBytes = usedBytes;
        LimitBytes = limitBytes;
    }
}

/// <summary>
/// Exception thrown when a user alias conflicts with a system alias name.
/// </summary>
public class AliasConflictException : LMSupplyException
{
    public string AliasName { get; }

    public AliasConflictException(string aliasName)
        : base($"Cannot register alias '{aliasName}': conflicts with a system alias.")
    {
        AliasName = aliasName;
    }
}

/// <summary>
/// Exception thrown when a user alias targets another user alias (chaining not allowed).
/// </summary>
public class AliasChainException : LMSupplyException
{
    public string AliasName { get; }
    public string TargetAlias { get; }

    public AliasChainException(string aliasName, string targetAlias)
        : base($"Cannot register alias '{aliasName}' targeting '{targetAlias}': user alias chaining is not allowed.")
    {
        AliasName = aliasName;
        TargetAlias = targetAlias;
    }
}

/// <summary>
/// Exception thrown when a native library load request would conflict with a different binary
/// already resident under the same library name and the caller opted into strict conflict
/// detection (see <c>RuntimeManagerOptions.FailOnRuntimeConflict</c>). The already-loaded binary
/// is left untouched -- this only fails the requesting call, since forcibly replacing a native
/// binary that other code may already hold handles into is not attempted.
/// </summary>
public class NativeLibraryConflictException : LMSupplyException
{
    /// <summary>
    /// Gets the normalized library name that conflicted.
    /// </summary>
    public string LibraryName { get; }

    /// <summary>
    /// Gets the path this request tried to load.
    /// </summary>
    public string RequestedPath { get; }

    /// <summary>
    /// Gets the path of the binary that is actually resident for this library name.
    /// </summary>
    public string LoadedPath { get; }

    public NativeLibraryConflictException(string libraryName, string requestedPath, string loadedPath)
        : base(
            $"Cannot load '{libraryName}' from '{requestedPath}': a different binary for the same " +
            $"library name is already resident from '{loadedPath}'. The already-loaded binary was " +
            "left in place -- native libraries are never unloaded mid-process. Set " +
            "RuntimeManagerOptions.FailOnRuntimeConflict = false (the default) to silently keep " +
            "using the resident binary instead of throwing.")
    {
        LibraryName = libraryName;
        RequestedPath = requestedPath;
        LoadedPath = loadedPath;
    }
}

/// <summary>
/// Exception thrown when no file of a model fits this machine's memory. <see cref="RequiredBytes"/> is what the smallest
/// one needs and <see cref="AvailableBytes"/> what there is; <see cref="FileName"/> names that file.
/// </summary>
public class ModelTooLargeException : ModelLoadException
{
    /// <summary>The smallest file of the model.</summary>
    public string FileName { get; }

    /// <summary>The memory, in bytes, loading <see cref="FileName"/> needs.</summary>
    public long RequiredBytes { get; }

    /// <summary>The memory, in bytes, a model may use on this machine.</summary>
    public long AvailableBytes { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ModelTooLargeException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="fileName">The smallest file of the model.</param>
    /// <param name="requiredBytes">The memory that file needs.</param>
    /// <param name="availableBytes">The memory a model may use.</param>
    /// <param name="modelId">The model, when known.</param>
    public ModelTooLargeException(string message, string fileName, long requiredBytes, long availableBytes, string? modelId = null)
        : base(message, modelId)
    {
        FileName = fileName;
        RequiredBytes = requiredBytes;
        AvailableBytes = availableBytes;
    }
}

/// <summary>
/// Exception thrown when a message carries an image and the loaded model cannot read one: a GGUF model loaded without its
/// image projector, or an ONNX generator model. The request is not sent, so the model never answers as if there had been
/// no image.
/// </summary>
public class ImageInputNotSupportedException : InferenceException
{
    /// <summary>The model the image was sent to.</summary>
    public string? ModelId { get; }

    /// <summary>
    /// Initializes a new instance of the <see cref="ImageInputNotSupportedException"/> class.
    /// </summary>
    /// <param name="message">The message that describes the failure.</param>
    /// <param name="modelId">The model, when known.</param>
    public ImageInputNotSupportedException(string message, string? modelId = null) : base(message)
    {
        ModelId = modelId;
    }
}
