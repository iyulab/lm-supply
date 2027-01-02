using AwesomeAssertions;
using LMSupply.Llama.Server;

namespace LMSupply.Llama.Tests.Server;

/// <summary>
/// The replacement rule every GGUF model (generator, embedder, reranker) uses for a server that exited: keep a live
/// lease, replace a dead one once — even under concurrent callers — and release the dead one.
/// </summary>
public class RestartingLeaseTests
{
    private sealed class FakeLease(int id) : IAsyncDisposable
    {
        public int Id { get; } = id;
        public bool Alive { get; set; } = true;
        public bool Disposed { get; private set; }

        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }

    private static (RestartingLease<FakeLease> Holder, Func<int> ReletCount) Make(FakeLease initial)
    {
        var next = initial.Id;
        var relets = 0;
        var holder = new RestartingLease<FakeLease>(
            initial,
            _ =>
            {
                Interlocked.Increment(ref relets);
                return Task.FromResult(new FakeLease(Interlocked.Increment(ref next)));
            },
            l => l.Alive,
            _ => "exit code 137",
            "test");
        return (holder, () => Volatile.Read(ref relets));
    }

    [Fact]
    public async Task A_live_lease_is_kept()
    {
        var first = new FakeLease(1);
        var (holder, relets) = Make(first);

        (await holder.GetAsync(TestContext.Current.CancellationToken)).Should().BeSameAs(first);
        relets().Should().Be(0);
    }

    [Fact]
    public async Task A_dead_lease_is_replaced_and_released()
    {
        var first = new FakeLease(1);
        var (holder, relets) = Make(first);
        first.Alive = false;

        var second = await holder.GetAsync(TestContext.Current.CancellationToken);

        second.Id.Should().Be(2);
        first.Disposed.Should().BeTrue("the dead lease goes back to the pool");
        holder.Current.Should().BeSameAs(second);
        relets().Should().Be(1);
    }

    [Fact]
    public async Task A_dead_lease_is_released_before_the_new_one_is_taken()
    {
        // A server that is up but cannot compute holds the memory the new one needs.
        var first = new FakeLease(1) { Alive = false };
        var releasedFirst = false;
        var holder = new RestartingLease<FakeLease>(
            first,
            _ =>
            {
                releasedFirst = first.Disposed;
                return Task.FromResult(new FakeLease(2));
            },
            l => l.Alive, _ => "", "test");

        await holder.GetAsync(TestContext.Current.CancellationToken);

        releasedFirst.Should().BeTrue();
    }

    [Fact]
    public async Task A_replacement_that_fails_is_tried_again_on_the_next_call()
    {
        var attempts = 0;
        var holder = new RestartingLease<FakeLease>(
            new FakeLease(1) { Alive = false },
            _ => ++attempts == 1 ? Task.FromException<FakeLease>(new IOException("no memory")) : Task.FromResult(new FakeLease(2)),
            l => l.Alive, _ => "", "test");

        var failing = () => holder.GetAsync(TestContext.Current.CancellationToken).AsTask();
        await failing.Should().ThrowAsync<IOException>();

        (await holder.GetAsync(TestContext.Current.CancellationToken)).Id.Should().Be(2);
    }

    [Fact]
    public async Task Concurrent_callers_replace_a_dead_lease_once()
    {
        var first = new FakeLease(1);
        var (holder, relets) = Make(first);
        first.Alive = false;

        var leases = await Task.WhenAll(Enumerable.Range(0, 16)
            .Select(_ => holder.GetAsync(TestContext.Current.CancellationToken).AsTask()));

        relets().Should().Be(1);
        leases.Select(l => l.Id).Distinct().Should().Equal(2);
    }

    [Fact]
    public async Task Dispose_releases_the_current_lease()
    {
        var first = new FakeLease(1);
        var (holder, _) = Make(first);

        await holder.DisposeAsync();

        first.Disposed.Should().BeTrue();
        var act = () => holder.GetAsync(TestContext.Current.CancellationToken).AsTask();
        await act.Should().ThrowAsync<ObjectDisposedException>();
    }
}
