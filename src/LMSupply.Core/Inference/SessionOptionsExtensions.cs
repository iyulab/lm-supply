using Microsoft.ML.OnnxRuntime;

namespace LMSupply.Inference;

/// <summary>
/// The ONNX Runtime session settings every LMSupply model takes from <see cref="LMSupplyOptionsBase"/>, applied in one
/// place so that no model type reads them differently.
/// </summary>
public static class SessionOptionsExtensions
{
    /// <summary>ONNX Runtime session configuration key: whether intra-op worker threads spin while waiting for work.</summary>
    public const string IntraOpAllowSpinningKey = "session.intra_op.allow_spinning";

    /// <summary>ONNX Runtime session configuration key: whether inter-op worker threads spin while waiting for work.</summary>
    public const string InterOpAllowSpinningKey = "session.inter_op.allow_spinning";

    /// <summary>
    /// Applies <see cref="LMSupplyOptionsBase.LogLevel"/> and <see cref="LMSupplyOptionsBase.ThreadCount"/> to
    /// <paramref name="sessionOptions"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The session's threads never spin-wait for work. ONNX Runtime's own default keeps the worker threads busy-waiting
    /// between the steps of a run and after it, which on a many-core machine costs up to ten times the CPU time and
    /// makes most models slower, not faster: threads that wait take the cores from the thread that works.
    /// </para>
    /// <para>
    /// With <see cref="LMSupplyOptionsBase.ThreadCount"/> set, the session uses that many intra-op and inter-op threads;
    /// without it, ONNX Runtime chooses (a thread per physical core).
    /// </para>
    /// </remarks>
    public static SessionOptions ApplyCommonOptions(this SessionOptions sessionOptions, LMSupplyOptionsBase options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return sessionOptions.ApplyCommonOptions(options.LogLevel, options.ThreadCount);
    }

    /// <summary>
    /// Applies a log level and a thread count to <paramref name="sessionOptions"/> — the same rules as
    /// <see cref="ApplyCommonOptions(SessionOptions, LMSupplyOptionsBase)"/>, for an options type that carries these two
    /// values without deriving from <see cref="LMSupplyOptionsBase"/>.
    /// </summary>
    public static SessionOptions ApplyCommonOptions(this SessionOptions sessionOptions, OrtLogLevel logLevel, int? threadCount)
    {
        ArgumentNullException.ThrowIfNull(sessionOptions);

        sessionOptions.LogSeverityLevel = (OrtLoggingLevel)(int)logLevel;
        sessionOptions.AddSessionConfigEntry(IntraOpAllowSpinningKey, "0");
        sessionOptions.AddSessionConfigEntry(InterOpAllowSpinningKey, "0");

        if (threadCount is { } threads)
        {
            if (threads < 1)
                throw new ArgumentOutOfRangeException(nameof(threadCount), threads, "ThreadCount must be at least 1, or null for the ONNX Runtime default.");

            sessionOptions.IntraOpNumThreads = threads;
            sessionOptions.InterOpNumThreads = threads;
        }

        return sessionOptions;
    }
}
