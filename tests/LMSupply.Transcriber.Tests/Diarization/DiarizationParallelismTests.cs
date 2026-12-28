using AwesomeAssertions;
using LMSupply.Transcriber.Audio;
using LMSupply.Transcriber.Diarization;

namespace LMSupply.Transcriber.Tests.Diarization;

/// <summary>How the diarizer spends CPU threads: on windows that run at once, not inside one small model run.</summary>
public sealed class DiarizationParallelismTests
{
    [Theory]
    [InlineData(ExecutionProvider.Cpu, null, 32, 16, 1)]
    [InlineData(ExecutionProvider.Auto, null, 64, 16, 1)]
    [InlineData(ExecutionProvider.Cpu, null, 8, 4, 1)]
    [InlineData(ExecutionProvider.Cpu, null, 1, 1, 1)]
    [InlineData(ExecutionProvider.Cpu, 3, 32, 3, 1)]
    [InlineData(ExecutionProvider.Cpu, 24, 32, 24, 1)]
    [InlineData(ExecutionProvider.CoreML, null, 32, 1, 4)]
    [InlineData(ExecutionProvider.Cuda, 2, 32, 1, 2)]
    public void Plan_GivesTheThreadsToTheWindows(
        ExecutionProvider provider, int? threadCount, int processors, int parallelRuns, int threadsPerRun)
        => SpeakerDiarizer.Plan(provider, threadCount, processors).Should().Be((parallelRuns, threadsPerRun));

    [Fact]
    public async Task AThreadCountBelowOne_IsRefusedAtTheLoad()
    {
        var ct = TestContext.Current.CancellationToken;
        var options = new SpeakerDiarizerOptions { ThreadCount = 0, DisableAutoDownload = true };

        await FluentActions.Awaiting(() => LocalSpeakerDiarizer.LoadAsync(options, cancellationToken: ct))
            .Should().ThrowAsync<ArgumentOutOfRangeException>().WithMessage("*ThreadCount*");
    }

    [Fact]
    public void ForEach_CoversEveryIndexOnce_AndNeverMoreThanTheDegreeAtOnce()
    {
        var seen = new int[200];
        int running = 0, most = 0;
        var gate = new Lock();

        SpeakerDiarizer.ForEach(seen.Length, 3, i =>
        {
            lock (gate)
                most = Math.Max(most, ++running);
            Thread.SpinWait(2000);
            Interlocked.Increment(ref seen[i]);
            lock (gate)
                running--;
        }, TestContext.Current.CancellationToken);

        seen.Should().OnlyContain(n => n == 1);
        most.Should().BeInRange(1, 3);
    }

    [Fact]
    public void ForEach_ThrowsWhatTheBodyThrew()
    {
        var act = () => SpeakerDiarizer.ForEach(
            8, 4, _ => throw new InvalidDataException("bad window"), TestContext.Current.CancellationToken);

        act.Should().ThrowExactly<InvalidDataException>().WithMessage("bad window");
    }

    [Fact]
    public void ForEach_StopsWhenCancelled()
    {
        using var cancelled = new CancellationTokenSource();
        var ran = 0;

        var act = () => SpeakerDiarizer.ForEach(100_000, 2, _ =>
        {
            if (Interlocked.Increment(ref ran) == 5)
                cancelled.Cancel();
        }, cancelled.Token);

        act.Should().Throw<OperationCanceledException>();
        ran.Should().BeLessThan(100_000);
    }

    [Fact]
    [Trait("Category", "Integration")]
    public async Task TheTurns_DoNotDependOnTheNumberOfThreads()
    {
        var ct = TestContext.Current.CancellationToken;
        var path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "meeting-three-voices.mp3");
        var samples = (await AudioProcessor.LoadAudioAsync(path, ct))[..(30 * AudioProcessor.WhisperSampleRate)];

        var turns = new List<IReadOnlyList<DiarizedTurn>>();
        foreach (var threads in new[] { 1, 8 })
        {
            await using var diarizer = await SpeakerDiarizer.LoadAsync(
                new SpeakerDiarizerOptions { Provider = ExecutionProvider.Cpu, ThreadCount = threads },
                localFilesOnly: false, progress: null, ct);
            turns.Add(diarizer.Diarize(samples, cancellationToken: ct));
        }

        turns[0].Should().NotBeEmpty();
        turns[1].Should().Equal(turns[0]);
    }
}
