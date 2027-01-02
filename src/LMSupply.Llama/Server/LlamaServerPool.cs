using System.Collections.Concurrent;
using System.Diagnostics;
using LMSupply.Download;

namespace LMSupply.Llama.Server;

/// <summary>
/// Pool for managing llama-server instances.
/// Reuses servers for the same model/backend/context configuration.
/// Automatically cleans up on process exit.
/// </summary>
public sealed class LlamaServerPool : IAsyncDisposable
{
    private static readonly Lazy<LlamaServerPool> _instance = new(
        () =>
        {
            var pool = new LlamaServerPool();
            RegisterForCleanup(pool);
            return pool;
        },
        LazyThreadSafetyMode.ExecutionAndPublication);

    private static bool _cleanupRegistered;

    /// <summary>
    /// Gets the singleton instance.
    /// </summary>
    public static LlamaServerPool Instance => _instance.Value;

    private readonly ConcurrentDictionary<string, PooledServer> _servers = new();
    private readonly SemaphoreSlim _createLock = new(1, 1);
    private readonly Timer _cleanupTimer;
    private bool _disposed;

    private static void RegisterForCleanup(LlamaServerPool pool)
    {
        if (_cleanupRegistered)
            return;

        _cleanupRegistered = true;

        // Register for process exit cleanup
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            // Synchronous cleanup on process exit
            pool.DisposeAsync().AsTask().GetAwaiter().GetResult();
        };

        // Also register for console cancel (Ctrl+C)
        try
        {
            Console.CancelKeyPress += (_, e) =>
            {
                // Allow cancellation to proceed after cleanup
                e.Cancel = false;
                pool.DisposeAsync().AsTask().GetAwaiter().GetResult();
            };
        }
        catch (Exception ex)
        {
            Trace.TraceInformation($"[LlamaServerPool] Console handler registration failed: {ex.Message}");
        }
    }

    /// <summary>
    /// Disposes the singleton instance and all pooled servers.
    /// Call this for explicit cleanup before application exit.
    /// </summary>
    public static async ValueTask DisposeInstanceAsync()
    {
        if (_instance.IsValueCreated)
        {
            await _instance.Value.DisposeAsync();
        }
    }

    /// <summary>
    /// Options for the server pool.
    /// </summary>
    public LlamaServerPoolOptions Options { get; }

    /// <summary>
    /// Creates a new server pool with default options.
    /// </summary>
    public LlamaServerPool() : this(new LlamaServerPoolOptions())
    {
    }

    /// <summary>
    /// Creates a new server pool with custom options.
    /// </summary>
    public LlamaServerPool(LlamaServerPoolOptions options)
    {
        Options = options;

        // Start cleanup timer
        _cleanupTimer = new Timer(
            CleanupIdleServers,
            null,
            options.CleanupInterval,
            options.CleanupInterval);
    }

    /// <summary>
    /// Leases a server for the specified configuration.
    /// Returns an existing server if available, or creates a new one.
    /// </summary>
    public async Task<ServerLease> LeaseAsync(
        string serverPath,
        LlamaServerConfig config,
        LlamaServerBackend backend,
        IProgress<DownloadProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var key = MakeKey(config.ModelPath, backend, config.ContextSize, config.Mode, config.RequireApiKey, config.LaunchIdentity);

        // Try to get existing server
        if (_servers.TryGetValue(key, out var pooledServer))
        {
            if (pooledServer.TryLease())
            {
                return new ServerLease(pooledServer, this, config.RequestTimeout);
            }

            // Server is busy or dead, try to create new one
        }

        // Create new server
        await _createLock.WaitAsync(cancellationToken);
        try
        {
            // Double-check after acquiring lock
            if (_servers.TryGetValue(key, out pooledServer))
            {
                if (pooledServer.TryLease())
                {
                    return new ServerLease(pooledServer, this, config.RequestTimeout);
                }
            }

            // A new GPU server needs memory the idle servers of other models are holding. Stop them
            // first — for every caller (generator, embedder, reranker), not only the ones that size
            // themselves against free VRAM before leasing. Idle servers of this same model stay.
            if (backend != LlamaServerBackend.Cpu)
            {
                await ReleaseIdleAsync(s => s.Backend != LlamaServerBackend.Cpu
                    && !string.Equals(s.ModelPath, config.ModelPath, StringComparison.OrdinalIgnoreCase), cancellationToken);
            }

            // An idle server of this model that runs with other options is superseded by the one starting now —
            // the caller asked for different options, and keeping both would hold the model twice.
            await ReleaseIdleAsync(s => s.Backend == backend
                && s.Mode == config.Mode
                && string.Equals(s.ModelPath, config.ModelPath, StringComparison.OrdinalIgnoreCase)
                && !string.Equals(s.LaunchIdentity, config.LaunchIdentity, StringComparison.Ordinal), cancellationToken);

            // Check server limit
            var activeCount = _servers.Values.Count(s => s.IsAlive);
            if (activeCount >= Options.MaxServers)
            {
                // Evict oldest idle server
                await EvictOldestIdleServerAsync();
            }

            // Start new server: from here the time goes into the server reading the weights.
            progress?.Report(new DownloadProgress
            {
                FileName = CacheManager.ReportedFileName(config.ModelPath),
                Phase = DownloadPhase.Loading
            });

            var serverProcess = await LlamaServerProcess.StartAsync(
                serverPath,
                config,
                backend,
                cancellationToken);

            var client = new LlamaServerClient(
                serverProcess.Info!.BaseUrl,
                maxContextLength: config.ContextSize,
                requestTimeout: config.RequestTimeout,
                apiKey: serverProcess.ApiKey);
            client.AttachServer(serverProcess);

            var newPooledServer = new PooledServer(
                key, serverProcess, client, config.ModelPath, backend, config.ContextSize, config.Mode, config.LaunchIdentity);
            newPooledServer.TryLease();

            // One that is still up (it failed to compute, and another model holds it) keeps its place in the pool, so that
            // it is stopped when that model lets go of it or the pool ends.
            if (_servers.TryRemove(key, out var replaced))
            {
                replaced.SetAside();
                _servers[replaced.Key] = replaced;
            }

            _servers[key] = newPooledServer;

            return new ServerLease(newPooledServer, this, config.RequestTimeout);
        }
        finally
        {
            _createLock.Release();
        }
    }

    /// <summary>
    /// The context of a running server of <paramref name="modelPath"/> that a load needing at least
    /// <paramref name="minContext"/> tokens can share — the smallest such context — or null when there is none.
    /// Leasing a server with that context shares it, whether or not another model is using it.
    /// </summary>
    internal int? FindSharableContext(
        string modelPath, LlamaServerBackend backend, ServerMode mode, int minContext, string? launchIdentity = null)
        => SelectSharableContext(
            _servers.Values.Select(s => new ResidentServer(s.ModelPath, s.Backend, s.Mode, s.ContextSize, s.IsAlive, s.LaunchIdentity)),
            modelPath,
            backend,
            mode,
            minContext,
            launchIdentity);

    /// <summary>The selection behind <see cref="FindSharableContext"/>, over a snapshot of the pool.</summary>
    internal static int? SelectSharableContext(
        IEnumerable<ResidentServer> servers,
        string modelPath,
        LlamaServerBackend backend,
        ServerMode mode,
        int minContext,
        string? launchIdentity = null)
        => servers
            .Where(s => s.IsAlive
                        && s.Backend == backend
                        && s.Mode == mode
                        && string.Equals(s.LaunchIdentity, launchIdentity, StringComparison.Ordinal)
                        && s.ContextSize >= minContext
                        && string.Equals(s.ModelPath, modelPath, StringComparison.OrdinalIgnoreCase))
            .Select(s => (int?)s.ContextSize)
            .Min();

    /// <summary>What <see cref="SelectSharableContext"/> needs to know about a pooled server.</summary>
    internal readonly record struct ResidentServer(
        string ModelPath, LlamaServerBackend Backend, ServerMode Mode, int ContextSize, bool IsAlive, string? LaunchIdentity = null);

    /// <summary>
    /// Returns a server to the pool. One that can no longer compute is stopped as soon as nothing uses it, rather than kept
    /// for the next load: it holds memory and serves nobody.
    /// </summary>
    internal async ValueTask ReleaseAsync(PooledServer server)
    {
        server.Release();
        if (server.Server.HasFailedToCompute)
            await TryRetireAsync(server).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets the current pool status.
    /// </summary>
    public PoolStatus GetStatus()
    {
        var servers = _servers.Values.ToList();

        return new PoolStatus
        {
            TotalServers = servers.Count,
            ActiveServers = servers.Count(s => s.IsInUse),
            IdleServers = servers.Count(s => s.IsAlive && !s.IsInUse),
            Entries = servers.Select(s => new PoolEntry
            {
                Key = s.Key,
                ModelPath = s.ModelPath,
                Backend = s.Backend,
                IsInUse = s.IsInUse,
                LastUsed = s.LastUsed,
                ProcessId = s.Server.Info?.ProcessId ?? 0
            }).ToList()
        };
    }

    /// <summary>
    /// Stops every pooled server that no model is using, now rather than after
    /// <see cref="LlamaServerPoolOptions.IdleTimeout"/>, and returns how many were stopped.
    /// </summary>
    /// <remarks>
    /// A server stays in the pool after the last model using it is disposed so that loading the same
    /// model again is fast. On a single GPU that idle server keeps its memory, and the next model to
    /// load gets less. A host that switches models calls this after disposing the old one. Starting a server
    /// on a GPU already stops the idle GPU servers of other models (a generator does so before it measures
    /// memory).
    /// A server a model is using is never stopped.
    /// </remarks>
    public Task<int> ReleaseIdleAsync(CancellationToken cancellationToken = default) => ReleaseIdleAsync(static _ => true, cancellationToken);

    /// <summary>
    /// <see cref="ReleaseIdleAsync(CancellationToken)"/> for the idle servers <paramref name="filter"/> selects.
    /// </summary>
    internal async Task<int> ReleaseIdleAsync(Func<PooledServer, bool> filter, CancellationToken cancellationToken = default)
    {
        var released = 0;
        foreach (var server in _servers.Values.Where(filter).ToList())
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (await TryRetireAsync(server).ConfigureAwait(false))
                released++;
        }
        return released;
    }

    /// <summary>
    /// Removes and stops <paramref name="server"/> if no lease holds it. The retire is atomic with
    /// <see cref="PooledServer.TryLease"/>: a lease taken concurrently either wins (and the server stays)
    /// or fails (and the caller starts a new server) — a leased server is never stopped under its model.
    /// </summary>
    private async Task<bool> TryRetireAsync(PooledServer server)
    {
        if (!server.TryRetire())
            return false;

        _servers.TryRemove(new KeyValuePair<string, PooledServer>(server.Key, server));
        await server.DisposeAsync().ConfigureAwait(false);
        return true;
    }

    private async Task EvictOldestIdleServerAsync()
    {
        foreach (var candidate in _servers.Values
            .Where(s => s.IsAlive && !s.IsInUse)
            .OrderBy(s => s.LastUsed)
            .ToList())
        {
            if (await TryRetireAsync(candidate))
                return;
        }
    }

    private async void CleanupIdleServers(object? state)
    {
        if (_disposed)
            return;

        var now = DateTimeOffset.UtcNow;
        await ReleaseIdleAsync(s => (now - s.LastUsed) > Options.IdleTimeout).ConfigureAwait(false);

        // Also remove dead servers. One that is up but failed to compute is not dead: a request may still be running on it,
        // and it is stopped when its last lease is released.
        var deadServers = _servers.Values.Where(s => !s.Server.IsRunning).ToList();
        foreach (var server in deadServers)
        {
            if (_servers.TryRemove(new KeyValuePair<string, PooledServer>(server.Key, server)))
            {
                await server.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    // RequireApiKey is part of the identity: a caller that asked for a keyed server must never be handed one without a key.
    // So is the launch identity: a caller that chose its own options must not be handed a server started with others.
    private static string MakeKey(
        string modelPath, LlamaServerBackend backend, int contextSize, ServerMode mode, bool requireApiKey, string? launchIdentity)
        => $"{modelPath}|{backend}|{contextSize}|{mode}|{(requireApiKey ? "key" : "open")}|{launchIdentity ?? "auto"}";

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;

        _disposed = true;

        await _cleanupTimer.DisposeAsync();
        _createLock.Dispose();

        foreach (var server in _servers.Values)
        {
            await server.DisposeAsync();
        }

        _servers.Clear();
    }
}

/// <summary>
/// Options for the server pool.
/// </summary>
public sealed class LlamaServerPoolOptions
{
    /// <summary>
    /// Maximum number of servers to keep in the pool.
    /// Default: 3.
    /// </summary>
    public int MaxServers { get; set; } = 3;

    /// <summary>
    /// Time after which an idle server is removed from the pool.
    /// Default: 10 minutes.
    /// </summary>
    public TimeSpan IdleTimeout { get; set; } = TimeSpan.FromMinutes(10);

    /// <summary>
    /// Interval for cleanup of idle servers.
    /// Default: 1 minute.
    /// </summary>
    public TimeSpan CleanupInterval { get; set; } = TimeSpan.FromMinutes(1);
}

/// <summary>
/// Counts the leases on a pooled server and retires it atomically: once <see cref="TryRetire"/> has
/// succeeded no lease can be acquired, and it succeeds only while no lease is held. Without that, a
/// server the idle sweep had picked could be leased in the gap before it was stopped.
/// </summary>
internal sealed class LeaseGate
{
    // Number of live leases; -1 once retired.
    private int _count;

    public bool IsHeld => Volatile.Read(ref _count) > 0;

    public bool IsRetired => Volatile.Read(ref _count) < 0;

    public bool TryAcquire()
    {
        while (true)
        {
            var count = Volatile.Read(ref _count);
            if (count < 0)
                return false;

            if (Interlocked.CompareExchange(ref _count, count + 1, count) == count)
                return true;
        }
    }

    public void Release()
    {
        if (Interlocked.Decrement(ref _count) < 0)
            throw new InvalidOperationException("A lease was released that was never acquired.");
    }

    public bool TryRetire() => Interlocked.CompareExchange(ref _count, -1, 0) == 0;
}

/// <summary>
/// A pooled llama-server instance.
/// </summary>
internal sealed class PooledServer : IAsyncDisposable
{
    private readonly LeaseGate _leases = new();
    private bool _disposed;

    public string Key { get; private set; }
    public LlamaServerProcess Server { get; }
    public LlamaServerClient Client { get; }
    public string ModelPath { get; }
    public LlamaServerBackend Backend { get; }
    public int ContextSize { get; }
    public ServerMode Mode { get; }
    public string? LaunchIdentity { get; }
    public DateTimeOffset LastUsed { get; private set; }

    public bool IsAlive => !_disposed && Server is { IsRunning: true, HasFailedToCompute: false };
    public bool IsInUse => _leases.IsHeld;

    public PooledServer(
        string key,
        LlamaServerProcess server,
        LlamaServerClient client,
        string modelPath,
        LlamaServerBackend backend,
        int contextSize,
        ServerMode mode,
        string? launchIdentity = null)
    {
        Key = key;
        LaunchIdentity = launchIdentity;
        Server = server;
        Client = client;
        ModelPath = modelPath;
        Backend = backend;
        ContextSize = contextSize;
        Mode = mode;
        LastUsed = DateTimeOffset.UtcNow;
    }

    public bool TryLease()
    {
        if (!IsAlive)
            return false;

        if (!_leases.TryAcquire())
            return false; // retired: the pool is stopping it

        LastUsed = DateTimeOffset.UtcNow;
        return true;
    }

    /// <summary>
    /// Marks the server retired when no lease holds it, so no lease can be taken afterwards;
    /// <see langword="false"/> when it is in use (or already retired).
    /// </summary>
    public bool TryRetire() => _leases.TryRetire();

    /// <summary>Gives up the key to a new server; the pool keeps this one under another until its last lease is gone.</summary>
    public void SetAside() => Key = $"{Key}|aside {Guid.NewGuid():N}";

    public void Release()
    {
        _leases.Release();
        LastUsed = DateTimeOffset.UtcNow;
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;

        _disposed = true;
        Client.Dispose();
        await Server.DisposeAsync();
    }
}

/// <summary>
/// A lease for a pooled server.
/// Disposing the lease returns the server to the pool.
/// </summary>
public sealed class ServerLease : IAsyncDisposable
{
    private readonly PooledServer _server;
    private readonly LlamaServerPool _pool;
    private bool _disposed;

    internal ServerLease(PooledServer server, LlamaServerPool pool, TimeSpan requestTimeout)
    {
        _server = server;
        _pool = pool;
        // This lease's own view: the pooled server is shared by every caller that loads the same
        // model, and the client it was created with carries the first caller's limit.
        Client = server.Client.WithRequestTimeout(requestTimeout);
    }

    /// <summary>
    /// Gets the server process.
    /// </summary>
    public LlamaServerProcess Server => _server.Server;

    /// <summary>
    /// Gets the HTTP client for the server.
    /// </summary>
    public LlamaServerClient Client { get; }

    /// <summary>
    /// Gets the backend being used.
    /// </summary>
    public LlamaServerBackend Backend => _server.Backend;

    /// <summary>
    /// Returns the server to the pool.
    /// </summary>
    public ValueTask DisposeAsync()
    {
        if (_disposed)
            return ValueTask.CompletedTask;

        _disposed = true;
        return _pool.ReleaseAsync(_server);
    }
}

/// <summary>
/// Status of the server pool.
/// </summary>
public sealed record PoolStatus
{
    public int TotalServers { get; init; }
    public int ActiveServers { get; init; }
    public int IdleServers { get; init; }
    public IReadOnlyList<PoolEntry> Entries { get; init; } = [];
}

/// <summary>
/// Information about a pooled server.
/// </summary>
public sealed record PoolEntry
{
    public required string Key { get; init; }
    public required string ModelPath { get; init; }
    public required LlamaServerBackend Backend { get; init; }
    public bool IsInUse { get; init; }
    public DateTimeOffset LastUsed { get; init; }
    public int ProcessId { get; init; }
}
