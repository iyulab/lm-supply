using LMSupply.Exceptions;

namespace LMSupply.Inference;

/// <summary>
/// Runs synchronous, potentially non-cancellable native inference work on the thread pool while
/// guaranteeing that control returns to the caller as soon as the supplied token is cancelled, or
/// once <see cref="DefaultTimeout"/> elapses if it never is.
/// </summary>
/// <remarks>
/// ONNX Runtime inference is a blocking native call. <c>Task.Run(work, token)</c> only checks the
/// token before scheduling, so once the native call starts the token is ignored. Wrapping the
/// resulting task in <c>WaitAsync(token)</c> re-projects the same token onto the await, so the
/// caller is unblocked the moment cancellation is requested — even when the underlying thread
/// remains blocked in native code. Best-effort native termination (freeing that thread) is handled
/// separately via ONNX <c>RunOptions.Terminate</c>, where a caller wires it up.
///
/// A caller that passes <see cref="CancellationToken.None"/> (or any token that is never
/// cancelled) previously had no bound at all: a cold DirectML kernel-init hang would block
/// forever, silently, with no exception and no progress indication. <see cref="DefaultTimeout"/>
/// closes that gap by always applying a bound, derived from the caller's own token when it can
/// time out and falling back to the default otherwise.
///
/// Lives in Core so every ONNX-backed module (Embedder, Transcriber, Translator, Synthesizer,
/// Segmenter, Ocr, Reranker, ImageGenerator, Detector, Captioner) shares the same bound instead
/// of re-deriving it per module.
/// </remarks>
public static class CancellableInference
{
    /// <summary>
    /// Upper bound applied when the caller's own <see cref="CancellationToken"/> cannot time out
    /// on its own (e.g. <see cref="CancellationToken.None"/>), so a hung GPU kernel does not leave it
    /// waiting forever. A large model on a slow or busy CPU can work longer than this in one call, so
    /// <see cref="RecoverableOnnxSession"/> does not apply it to a CPU session.
    /// </summary>
    public static readonly TimeSpan DefaultTimeout = TimeSpan.FromSeconds(60);

    /// <summary>
    /// Executes <paramref name="work"/> on the thread pool and returns when it completes, when
    /// <paramref name="cancellationToken"/> is cancelled, or when <paramref name="timeout"/>
    /// (<see cref="DefaultTimeout"/> if omitted) elapses — whichever comes first.
    /// </summary>
    /// <typeparam name="T">Result type produced by the inference delegate.</typeparam>
    /// <param name="work">The synchronous inference delegate to run.</param>
    /// <param name="cancellationToken">Token whose cancellation returns control to the caller.</param>
    /// <param name="timeout">
    /// Overrides <see cref="DefaultTimeout"/> for this call. Applies regardless of whether
    /// <paramref name="cancellationToken"/> can itself time out.
    /// </param>
    /// <returns>The inference result.</returns>
    /// <exception cref="OperationCanceledException">Thrown when <paramref name="cancellationToken"/> is cancelled before completion.</exception>
    /// <exception cref="InferenceTimeoutException">Thrown when the timeout elapses without the caller having cancelled.</exception>
    public static Task<T> RunAsync<T>(Func<T> work, CancellationToken cancellationToken, TimeSpan? timeout = null) =>
        RunAsync(_ => work(), timeout ?? DefaultTimeout, cancellationToken);

    /// <summary>
    /// As the overload above, for work that knows when the native call begins: it receives an action that starts the
    /// bound from that moment, so the time it queued before is not part of it. Until the action is called only
    /// <paramref name="initialBound"/> applies; calling it again starts the bound anew.
    /// </summary>
    internal static async Task<T> RunAsync<T>(
        Func<Action<TimeSpan>, T> work, TimeSpan initialBound, CancellationToken cancellationToken)
    {
        var bound = initialBound;
        var gate = new object();
        var finished = false;
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(initialBound);

        void StartBound(TimeSpan value)
        {
            // Work the caller has already left may still get here; its source is disposed by then.
            lock (gate)
            {
                if (finished)
                    return;
                bound = value;
                timeoutCts.CancelAfter(value);
            }
        }

        try
        {
            return await Task.Run(() => work(StartBound), cancellationToken).WaitAsync(timeoutCts.Token);
        }
        catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
        {
            // timeoutCts fired, and it wasn't because the caller's own token was cancelled --
            // the timeout itself elapsed.
            throw new InferenceTimeoutException(bound);
        }
        finally
        {
            lock (gate)
                finished = true;
        }
    }
}
