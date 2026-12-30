using LMSupply.Testing;
using System.Diagnostics;
using System.Reflection;
using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.Inference;
using Microsoft.ML.OnnxRuntime;

namespace LMSupply.Core.Tests.Inference;

/// <summary>
/// Entry-condition tests for <see cref="RecoverableOnnxSession"/>'s two recovery paths. The
/// sessions here are null and the model path nonexistent, so every recovery attempt fails at
/// session creation — which is enough to observe whether the path was entered, what it logged, and
/// that a provider is never retried twice. The positive path (a real replacement session) needs a
/// real model and is exercised by the module samples instead.
/// </summary>
public class RecoverableOnnxSessionTests
{
    private sealed class WarningCapture : TraceListener
    {
        // Trace.Listeners is process-wide: other tests running in parallel write here while an assertion enumerates.
        private readonly System.Collections.Concurrent.ConcurrentQueue<string> _warnings = new();
        public IReadOnlyList<string> Warnings => [.. _warnings];
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { if (message is not null) _warnings.Enqueue(message); }
        public override void TraceEvent(TraceEventCache? e, string source, TraceEventType eventType, int id, string? message, params object?[]? data)
        {
            if (eventType == TraceEventType.Warning && message is not null) _warnings.Enqueue(message);
        }
    }

    private static RecoverableOnnxSession Create(ExecutionProvider requested, params string[] active)
        => new(null!, active, active.Any(p => !p.Contains("CPU")), requested, "/nonexistent/recoverable-test.onnx", logPrefix: "[TestEngine]");

    private static OnnxRuntimeException OnnxCrash(string message)
    {
        var errorCodeType = typeof(OnnxRuntimeException).Assembly.GetType("Microsoft.ML.OnnxRuntime.ErrorCode")!;
        var errorCode = Enum.ToObject(errorCodeType, 6); // RuntimeException
        return (OnnxRuntimeException)Activator.CreateInstance(
            typeof(OnnxRuntimeException), BindingFlags.NonPublic | BindingFlags.Instance, null, [errorCode, message], null)!;
    }

    // The default bound catches a GPU kernel that hangs; a CPU run that is slow but working must not be ended by it.
    [Fact]
    public void BoundFor_ACpuSession_HasNoDefaultBound()
    {
        RecoverableOnnxSession.BoundFor(isGpuActive: false, requested: null).Should().Be(Timeout.InfiniteTimeSpan);
        RecoverableOnnxSession.BoundFor(isGpuActive: true, requested: null).Should().Be(CancellableInference.DefaultTimeout);
        RecoverableOnnxSession.BoundFor(isGpuActive: false, TimeSpan.FromSeconds(5)).Should().Be(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public void TryRecoverAfterTimeout_GpuActiveUnderAuto_EntersFallback_UsesCallerPrefix()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            using var session = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");

            session.TryRecoverAfterTimeout(new InferenceTimeoutException(TimeSpan.FromSeconds(60)))
                .Should().BeFalse("replacement creation fails on a nonexistent model");

            session.TryRecoverAfterTimeout(new InferenceTimeoutException(TimeSpan.FromSeconds(60))).Should().BeFalse();

            capture.Warnings.Count(w => w.StartsWith("[TestEngine]", StringComparison.Ordinal) && w.Contains("timed out on CoreML"))
                .Should().Be(1, "a provider that already failed once is not tried again");
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Theory]
    [InlineData(ExecutionProvider.Cpu, "CPUExecutionProvider")]
    [InlineData(ExecutionProvider.Auto, "CPUExecutionProvider")]
    public void TryRecoverAfterTimeout_NothingBelowCpu_DoesNothing(ExecutionProvider requested, string active)
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            using var session = Create(requested, active);

            session.TryRecoverAfterTimeout(new InferenceTimeoutException(TimeSpan.FromSeconds(60))).Should().BeFalse();
            capture.Warnings.Should().NotContain(w => w.StartsWith("[TestEngine]", StringComparison.Ordinal) && w.Contains("timed out on"));
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Fact]
    public void TryFallback_GpuCrash_EntersFallback_AndBlacklistsProviderForTimeoutToo()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            using var session = Create(ExecutionProvider.CoreML, "CoreMLExecutionProvider", "CPUExecutionProvider");

            session.TryFallback(OnnxCrash("simulated DML crash")).Should().BeFalse();
            capture.Warnings.Should().Contain(w => w.StartsWith("[TestEngine]", StringComparison.Ordinal) && w.Contains("Inference failed on CoreML"));

            // The same provider is not retried by the other recovery path either — one blacklist.
            session.TryRecoverAfterTimeout(new InferenceTimeoutException(TimeSpan.FromSeconds(60))).Should().BeFalse();
            capture.Warnings.Count(w => w.StartsWith("[TestEngine]", StringComparison.Ordinal) && w.Contains("Attempting fallback")).Should().Be(1);
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Fact]
    public void Run_CancelledToken_ThrowsOperationCanceled_WithoutFallback()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        using var session = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        // Gate acquisition observes the token before any work runs.
        var act = () => session.Run<int>((_, _) => throw new InvalidOperationException("must not run"), cts.Token);

        act.Should().Throw<OperationCanceledException>();
    }

    [Fact]
    public void Run_CpuRequested_CrashSurfacesWithoutFallbackAttempt()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            using var session = Create(ExecutionProvider.Cpu, "CPUExecutionProvider");

            var act = () => session.Run<int>((_, _) => throw OnnxCrash("cpu crash"));

            act.Should().Throw<OnnxRuntimeException>();
            capture.Warnings.Should().NotContain(w => w.StartsWith("[TestEngine]", StringComparison.Ordinal));
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    // Below the CPU there is nothing: another session would be a second copy of the model beside the one that failed, which a
    // run that failed for lack of memory cannot afford.
    [Fact]
    public void Run_CrashOnTheCpuUnderAuto_SurfacesWithoutLoadingTheModelAgain()
    {
        var replacements = 0;
        using var session = new RecoverableOnnxSession(null!, ["CPUExecutionProvider"], false, ExecutionProvider.Auto, "/nonexistent/model.onnx")
        {
            ReplacementFactory = () =>
            {
                replacements++;
                throw new InvalidOperationException("must not load the model again");
            },
        };
        var crash = OnnxCrash("Failed to allocate memory for requested buffer of size 1342177280");
        var runs = 0;

        var act = () => session.Run<int>((_, _) => { runs++; throw crash; }, TestContext.Current.CancellationToken);

        act.Should().Throw<OnnxRuntimeException>().Which.Should().BeSameAs(crash);
        (runs, replacements).Should().Be((1, 0));
        session.Blacklist.Contains(ExecutionProvider.Cpu).Should().BeFalse();
        session.Run((_, _) => 42, TestContext.Current.CancellationToken).Should().Be(42);
    }

    [Fact]
    public async Task Dispose_RunStillInFlightOnCurrentHandle_LeaksInsteadOfDisposing()
    {
        // No runtime download: a session here fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        // A caller-side timeout unblocks the caller but leaves the
        // native call running -- and TryRecoverAfterTimeout only moves that handle aside when a
        // fallback exists. On a CPU-requested session (the reported configuration) it returns
        // false immediately, so the in-flight run stays on the *current* handle. Disposing it
        // there is an access violation that takes the process down, uncatchable, which is exactly
        // the reported symptom. Dispose must poll the gate for the current handle too, not only
        // for abandoned ones.
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            var ct = TestContext.Current.CancellationToken;
            var session = Create(ExecutionProvider.Cpu, "CPUExecutionProvider");
            using var runEntered = new ManualResetEventSlim(false);
            using var releaseRun = new ManualResetEventSlim(false);

            // Stands in for a native Run that has not returned: it holds the handle's gate for as
            // long as the real one would.
            var inFlight = Task.Run(() => session.Run((_, _) =>
            {
                runEntered.Set();
                releaseRun.Wait(TimeSpan.FromSeconds(30), ct);
                return 0;
            }, ct), ct);

            runEntered.Wait(TimeSpan.FromSeconds(10), ct).Should().BeTrue("the run must be in flight before disposing");

            session.Dispose();

            capture.Warnings.Should().Contain(
                w => w.StartsWith("[TestEngine]", StringComparison.Ordinal) && w.Contains("Leaking a session"),
                "a session whose run has not returned must be leaked, never disposed under the call");

            releaseRun.Set();
            (await inFlight).Should().Be(0, "the in-flight run must still complete normally");
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Fact]
    public void Dispose_NoRunInFlight_ReclaimsNormally()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        // The other half: with the gate free there is nothing to protect, so Dispose must reclaim
        // rather than leak -- otherwise the fix above would turn every teardown into a leak.
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            var session = Create(ExecutionProvider.Cpu, "CPUExecutionProvider");
            session.Run((_, _) => 1, TestContext.Current.CancellationToken).Should().Be(1);

            session.Dispose();

            capture.Warnings.Should().NotContain(w => w.Contains("Leaking a session"));
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Fact]
    public void Run_AfterDispose_Throws()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var session = Create(ExecutionProvider.Cpu, "CPUExecutionProvider");
        session.Dispose();

        var act = () => session.Run((_, _) => 1);

        act.Should().Throw<ObjectDisposedException>();
    }

    [Fact]
    public async Task Run_GpuCrash_FallbackFails_RethrowsOriginal_AndReleasesGate()
    {
        // No runtime download: a session here fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            using var session = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");
            var crash = OnnxCrash("simulated DML crash");
            var ct = TestContext.Current.CancellationToken;

            var act = () => session.Run<int>((_, _) => throw crash, ct);

            // The fallback path is entered (replacement creation fails on the nonexistent model), and
            // the original exception — not a wrapper — reaches the caller.
            act.Should().Throw<OnnxRuntimeException>().Which.Should().BeSameAs(crash);
            capture.Warnings.Should().Contain(w => w.StartsWith("[TestEngine]", StringComparison.Ordinal) && w.Contains("Inference failed on CoreML"));

            // The gate was released on the way out: a second run on the same session must not deadlock.
            var runsAgain = Task.Run(() => session.Run((_, _) => 42, ct), ct);
            var winner = await Task.WhenAny(runsAgain, Task.Delay(TimeSpan.FromSeconds(5), ct));
            winner.Should().BeSameAs(runsAgain, "the crashed run must release the session gate");
            (await runsAgain).Should().Be(42);
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Fact]
    public void SharedBlacklist_SiblingFailure_MakesOtherSessionLeaveProviderBeforeItsNextRun()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var capture = new WarningCapture();
        Trace.Listeners.Add(capture);
        try
        {
            var shared = new ProviderBlacklist();
            using var encoder = new RecoverableOnnxSession(null!, ["CoreMLExecutionProvider", "CPUExecutionProvider"], true,
                ExecutionProvider.Auto, "/nonexistent/encoder.onnx", logPrefix: "[Encoder]", blacklist: shared);
            using var decoder = new RecoverableOnnxSession(null!, ["CoreMLExecutionProvider", "CPUExecutionProvider"], true,
                ExecutionProvider.Auto, "/nonexistent/decoder.onnx", logPrefix: "[Decoder]", blacklist: shared);

            // The encoder fails on CoreML. Replacement creation fails (nonexistent model), but the
            // provider is now on the blacklist both sessions consult.
            encoder.TryFallback(OnnxCrash("simulated DML crash")).Should().BeFalse();
            shared.Contains(ExecutionProvider.CoreML).Should().BeTrue();
            decoder.Blacklist.Should().BeSameAs(shared);

            // The decoder has not failed itself, yet its next run first tries to leave CoreML
            // because a sibling blacklisted it — observable as the [Decoder] fallback attempt. With
            // no replacement available it runs where it is rather than failing the caller.
            var ran = false;
            decoder.Run((_, _) => { ran = true; return 0; }, TestContext.Current.CancellationToken);

            ran.Should().BeTrue();
            capture.Warnings.Should().Contain(w => w.StartsWith("[Decoder]", StringComparison.Ordinal) && w.Contains("blacklisted by another session"));
        }
        finally { Trace.Listeners.Remove(capture); }
    }

    [Fact]
    public void FromResult_SeedsBlacklist_WithProvidersTheLoadTimeChainSawFail()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        var shared = new ProviderBlacklist();
        var loadedOnCpuAfterDmlRefusedIt = new SessionCreationResult
        {
            Session = null!,
            RequestedProvider = ExecutionProvider.Auto,
            ActiveProviders = ["CPUExecutionProvider"],
            FailedProviders = [ExecutionProvider.CoreML]
        };

        using var encoder = RecoverableOnnxSession.FromResult(loadedOnCpuAfterDmlRefusedIt, "/nonexistent/encoder.onnx", blacklist: shared);

        // A sibling created afterwards consults the same blacklist, so it will not try CoreML.
        shared.Contains(ExecutionProvider.CoreML).Should().BeTrue();
        encoder.Blacklist.Contains(ExecutionProvider.CoreML).Should().BeTrue();
    }

    // Runs of one session queue. The bound is for a kernel that hangs, so a run that only waited its turn keeps the GPU.
    [Fact]
    public async Task RunWithRecovery_RunsThatQueueLongerThanTheBound_AllFinishOnTheGpu()
    {
        using var runtime = BundledRuntime.Absent();
        var ct = TestContext.Current.CancellationToken;
        using var session = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");

        var runs = Enumerable.Range(0, 5).Select(i => session.RunWithRecoveryAsync((_, _) =>
        {
            Thread.Sleep(400);
            return i;
        }, TimeSpan.FromSeconds(1.5), ct)).ToArray();

        (await Task.WhenAll(runs)).Should().Equal(0, 1, 2, 3, 4);
        session.IsGpuActive.Should().BeTrue();
        session.Blacklist.Contains(ExecutionProvider.CoreML).Should().BeFalse();
    }

    [Fact]
    public async Task RunWithRecovery_TheRunInFrontHangs_TheQueueMovesToTheReplacementWithIt()
    {
        var ct = TestContext.Current.CancellationToken;
        using var release = new ManualResetEventSlim(false);
        using var entered = new ManualResetEventSlim(false);
        var replacements = 0;
        var session = new RecoverableOnnxSession(null!, ["CoreMLExecutionProvider", "CPUExecutionProvider"], true,
            ExecutionProvider.Auto, "/nonexistent/queue.onnx", logPrefix: "[Queue]")
        {
            ReplacementFactory = () =>
            {
                Interlocked.Increment(ref replacements);
                return new SessionCreationResult
                {
                    Session = null!,
                    RequestedProvider = ExecutionProvider.Auto,
                    ActiveProviders = ["CPUExecutionProvider"],
                };
            },
        };
        try
        {
            var hangsOnce = 0;
            var first = session.RunWithRecoveryAsync((_, _) =>
            {
                if (Interlocked.Exchange(ref hangsOnce, 1) == 0)
                {
                    entered.Set();
                    release.Wait(TimeSpan.FromSeconds(30), ct);
                }

                return "first";
            }, TimeSpan.FromSeconds(1), ct);
            entered.Wait(TimeSpan.FromSeconds(10), ct).Should().BeTrue();
            var queued = Enumerable.Range(0, 3).Select(i => session.RunWithRecoveryAsync((_, _) => $"queued {i}", TimeSpan.FromSeconds(1), ct)).ToArray();

            (await first.WaitAsync(TimeSpan.FromSeconds(20), ct)).Should().Be("first");
            (await Task.WhenAll(queued).WaitAsync(TimeSpan.FromSeconds(20), ct)).Should().Equal("queued 0", "queued 1", "queued 2");
            session.IsGpuActive.Should().BeFalse();
            replacements.Should().Be(1, "one hang moves the session down one provider, however many runs waited behind it");
        }
        finally
        {
            release.Set();
            session.Dispose();
        }
    }

    [Fact]
    public async Task RunWithRecovery_TheRunInFrontHangs_AndNothingReplacesTheSession_AQueuedRunEndsToo()
    {
        using var runtime = BundledRuntime.Absent();
        var ct = TestContext.Current.CancellationToken;
        using var release = new ManualResetEventSlim(false);
        using var entered = new ManualResetEventSlim(false);
        using var session = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");
        try
        {
            var first = session.RunWithRecoveryAsync((_, _) =>
            {
                entered.Set();
                release.Wait(TimeSpan.FromSeconds(30), ct);
                return 0;
            }, TimeSpan.FromSeconds(1), ct);
            entered.Wait(TimeSpan.FromSeconds(10), ct).Should().BeTrue();
            var queued = session.RunWithRecoveryAsync((_, _) => 1, TimeSpan.FromSeconds(1), ct);

            await FluentActions.Awaiting(() => first.WaitAsync(TimeSpan.FromSeconds(20), ct)).Should().ThrowAsync<InferenceTimeoutException>();
            await FluentActions.Awaiting(() => queued.WaitAsync(TimeSpan.FromSeconds(20), ct)).Should().ThrowAsync<InferenceTimeoutException>();
        }
        finally { release.Set(); }
    }

    [Fact]
    public async Task RunWithRecovery_CancelledWhileQueued_EndsAtOnce()
    {
        using var runtime = BundledRuntime.Absent();
        var ct = TestContext.Current.CancellationToken;
        using var release = new ManualResetEventSlim(false);
        using var entered = new ManualResetEventSlim(false);
        using var cancel = new CancellationTokenSource();
        using var session = Create(ExecutionProvider.Cpu, "CPUExecutionProvider");
        var first = session.RunWithRecoveryAsync((_, _) =>
        {
            entered.Set();
            release.Wait(TimeSpan.FromSeconds(30), ct);
            return 0;
        }, cancellationToken: ct);
        entered.Wait(TimeSpan.FromSeconds(10), ct).Should().BeTrue();
        var ran = false;
        var queued = session.RunWithRecoveryAsync((_, _) => ran = true, cancellationToken: cancel.Token);

        await cancel.CancelAsync();

        await FluentActions.Awaiting(() => queued.WaitAsync(TimeSpan.FromSeconds(10), ct)).Should().ThrowAsync<OperationCanceledException>();
        release.Set();
        (await first).Should().Be(0);
        ran.Should().BeFalse();
    }

    [Fact]
    public void PrivateBlacklist_IsPerSession_ByDefault()
    {
        // No runtime download: a fallback session fails to provision instead of fetching ONNX Runtime from the feed
        using var runtime = BundledRuntime.Absent();
        using var a = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");
        using var b = Create(ExecutionProvider.Auto, "CoreMLExecutionProvider", "CPUExecutionProvider");

        a.TryFallback(OnnxCrash("simulated DML crash")).Should().BeFalse();

        a.Blacklist.Contains(ExecutionProvider.CoreML).Should().BeTrue();
        b.Blacklist.Contains(ExecutionProvider.CoreML).Should().BeFalse("sessions created without a shared blacklist do not influence each other");
    }
}
