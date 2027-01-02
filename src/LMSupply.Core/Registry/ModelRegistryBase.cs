using System.Collections.Concurrent;
using System.Diagnostics;
using LMSupply.Exceptions;
using LMSupply.Hardware;

namespace LMSupply;

/// <summary>
/// Abstract base class for all domain model registries.
/// Provides unified resolution for system aliases, user aliases, model IDs, and fallbacks.
/// </summary>
/// <remarks>
/// Resolution order: auto -> user alias -> system alias -> catalog key -> full ID -> short name -> local path -> HF fallback.
/// <para>
/// A catalog entry is identified by its <see cref="IModelInfoBase.CatalogKey"/>, not by its id: a repository can hold
/// several models, and their entries then share the id. Entries with one key are one model under several aliases and
/// are listed once; a full ID or a short name that several models share resolves to the first of them registered.
/// </para>
/// </remarks>
public abstract class ModelRegistryBase<TModelInfo> : IModelRegistry<TModelInfo>
    where TModelInfo : IModelInfoBase
{
    private readonly Dictionary<string, TModelInfo> _systemAliases
        = new(StringComparer.OrdinalIgnoreCase);

    private readonly ConcurrentDictionary<string, string> _userAliases
        = new(StringComparer.OrdinalIgnoreCase);

    private readonly Dictionary<string, TModelInfo> _modelsByKey
        = new(StringComparer.OrdinalIgnoreCase);

    private readonly Dictionary<string, TModelInfo> _modelsById
        = new(StringComparer.OrdinalIgnoreCase);

    private readonly Dictionary<string, TModelInfo> _modelsByShortName
        = new(StringComparer.OrdinalIgnoreCase);

    private readonly List<TModelInfo> _allModels = [];

    private readonly SortedDictionary<ModelTier, TModelInfo> _tiers = [];

    protected ModelRegistryBase(IEnumerable<TModelInfo> systemModels)
    {
        foreach (var model in systemModels)
        {
            _systemAliases[model.AliasName] = model;

            // A key seen before is the same model under another alias; a new key is another model, even under an id
            // seen before.
            if (_modelsByKey.TryAdd(model.CatalogKey, model))
                _allModels.Add(model);

            if (!_modelsById.ContainsKey(model.Id))
                _modelsById[model.Id] = model;

            var shortName = model.Id.Contains('/')
                ? model.Id.Split('/').Last()
                : model.Id;
            if (!_modelsByShortName.ContainsKey(shortName))
                _modelsByShortName[shortName] = model;
        }

        // A rung is held by one model. The rung's name is an alias of it, so 'balanced' means the same thing in every
        // domain; two different models on one rung is a catalog defect, not something to pick between at run time.
        foreach (var model in systemModels)
        {
            if (model.Tier is not { } tier)
                continue;

            if (_tiers.TryGetValue(tier, out var holder)
                && !holder.CatalogKey.Equals(model.CatalogKey, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"[{GetType().Name}] Rung '{tier.Alias()}' is claimed by two models: '{holder.CatalogKey}' and '{model.CatalogKey}'.");
            }

            _tiers[tier] = model;
            var alias = tier.Alias();
            if (_systemAliases.TryGetValue(alias, out var named))
            {
                if (!named.CatalogKey.Equals(model.CatalogKey, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException(
                        $"[{GetType().Name}] The alias '{alias}' names '{named.CatalogKey}' but the rung of that name is held by '{model.CatalogKey}'.");
            }
            else
            {
                _systemAliases[alias] = model;
            }
        }
    }

    /// <summary>
    /// Names this domain retired, each with the name that replaced it. A loader that is handed one answers with the
    /// new name instead of "not found". This is a bridge for the people who typed the old name, not a way to resolve
    /// it: the old name never loads anything.
    /// </summary>
    /// <remarks>COMPAT: delete the entries a release after they were added — see the CHANGELOG line that renamed them.</remarks>
    protected virtual IReadOnlyDictionary<string, string> RetiredAliases { get; } = new Dictionary<string, string>();

    /// <summary>
    /// When <paramref name="name"/> is an alias this domain retired, or a user alias that points at one, the sentence
    /// that says what replaced it; otherwise <see langword="null"/>. Loaders append it to their "unknown model" message.
    /// </summary>
    public string? DescribeRetiredAlias(string? name)
    {
        if (string.IsNullOrWhiteSpace(name))
            return null;

        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(name);
        if (_userAliases.TryGetValue(baseId, out var targetId))
        {
            return FindRetired(targetId) is var (target, replacement)
                ? $"'{baseId}' points at '{target}', which is no longer an alias; {replacement}."
                : null;
        }

        return FindRetired(baseId) is var (retired, retiredReplacement)
            ? $"'{retired}' is no longer an alias; {retiredReplacement}."
            : null;
    }

    // The retired name <paramref name="id"/> stands for and what replaced it, or null when it is not retired.
    private (string Retired, string Replacement)? FindRetired(string id)
    {
        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(id);
        foreach (var (retired, replacement) in RetiredAliases)
        {
            if (retired.Equals(baseId, StringComparison.OrdinalIgnoreCase))
                return (retired, replacement);
        }

        return null;
    }

    /// <inheritdoc />
    public IReadOnlyList<ModelTierEntry<TModelInfo>> GetTiers()
        => _tiers.Select(kv => new ModelTierEntry<TModelInfo>(kv.Key, kv.Key.Alias(), kv.Value)).ToList();

    /// <inheritdoc />
    public bool TryResolveTier(ModelTier tier, out TModelInfo? modelInfo, TierFallback fallback = TierFallback.None)
    {
        if (_tiers.TryGetValue(tier, out modelInfo))
            return true;

        modelInfo = default;
        switch (fallback)
        {
            case TierFallback.Lower:
                foreach (var (rung, model) in _tiers.Reverse())
                {
                    if (rung < tier)
                    {
                        modelInfo = model;
                        return true;
                    }
                }
                break;
            case TierFallback.Higher:
                foreach (var (rung, model) in _tiers)
                {
                    if (rung > tier)
                    {
                        modelInfo = model;
                        return true;
                    }
                }
                break;
        }

        return false;
    }

    /// <inheritdoc />
    public TModelInfo ResolveTier(ModelTier tier, TierFallback fallback = TierFallback.None)
    {
        if (TryResolveTier(tier, out var modelInfo, fallback))
            return modelInfo!;

        var held = _tiers.Count == 0
            ? "this domain has no ladder"
            : "it holds " + string.Join(", ", _tiers.Keys.Select(t => t.Alias()));
        throw new UnknownModelException(
            $"The '{tier.Alias()}' rung holds no model in this domain; {held}.", tier.Alias());
    }

    /// <inheritdoc />
    public TModelInfo Resolve(string modelIdOrAlias)
    {
        if (TryResolve(modelIdOrAlias, out var modelInfo))
            return modelInfo!;

        throw new UnknownModelException(NotFoundMessage(modelIdOrAlias), modelIdOrAlias, DescribeRetiredAlias(modelIdOrAlias));
    }

    // What the caller does next is to pick one the registry knows, so the message lists them.
    private const int AliasesListed = 24;

    private string NotFoundMessage(string modelIdOrAlias)
    {
        var problem = string.IsNullOrWhiteSpace(modelIdOrAlias)
            ? "The model id or alias is empty."
            : $"Model '{modelIdOrAlias}' not found in registry.";
        if (DescribeRetiredAlias(modelIdOrAlias) is { } retired)
            problem += " " + retired;

        var aliases = _systemAliases.Keys
            .Concat(_userAliases.Keys)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(a => a, StringComparer.OrdinalIgnoreCase)
            .ToList();
        if (aliases.Count == 0)
            return problem;

        var listed = string.Join(", ", aliases.Take(AliasesListed)) + (aliases.Count > AliasesListed ? ", ..." : "");
        return $"{problem} Known aliases: {listed}. GetAvailableModels() lists them with the model each stands for.";
    }

    /// <inheritdoc />
    public bool TryResolve(string modelIdOrAlias, out TModelInfo? modelInfo)
    {
        modelInfo = default;

        if (string.IsNullOrWhiteSpace(modelIdOrAlias))
            return false;

        // Strip variant qualifier if present (e.g., "frontier:fp16" → "frontier")
        // Qualifier is handled by the loading layer via LMSupplyOptionsBase.SplitQualifier
        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(modelIdOrAlias);

        // 1. "auto"
        if (baseId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            modelInfo = GetAutoModel();
            return true;
        }

        // 2. User alias -> resolve target (no re-entry to user aliases).
        // Invariant: a registered user alias resolves, unless its target is a name this domain retired (a retired name
        // loads nothing, and the not-found message says what replaced it). If the target is not otherwise resolvable
        // (e.g. a "gguf:*" domain identifier), trust the user's explicit mapping and fall back on the TARGET — never on
        // the alias name.
        if (_userAliases.TryGetValue(baseId, out var targetId))
        {
            if (TryResolveInternal(targetId, out modelInfo))
                return true;

            if (FindRetired(targetId) is not null)
                return false;

            modelInfo = CreateFallbackModelInfo(targetId);
            return true;
        }

        // 3-8. Standard resolution
        return TryResolveInternal(baseId, out modelInfo);
    }

    /// <summary>
    /// Like <see cref="TryResolve"/>, but only what the catalog actually knows: <c>auto</c>, a system or
    /// user alias, a catalog key, a full model id or a short name. A local path or a repository id the catalog has no
    /// entry for is <see langword="false"/> — <see cref="TryResolve"/> answers those with a fallback
    /// entry whose values (dimensions, pooling, length, subfolder) are placeholders, and a loader that
    /// took that placeholder for a declaration read the model wrongly. <paramref name="resolvedId"/> is
    /// the id to load when this returns <see langword="false"/>: the user alias's target if there was
    /// one, otherwise the input without its variant qualifier.
    /// </summary>
    public bool TryResolveCatalog(string modelIdOrAlias, out TModelInfo? modelInfo, out string resolvedId)
    {
        modelInfo = default;
        resolvedId = modelIdOrAlias;

        if (string.IsNullOrWhiteSpace(modelIdOrAlias))
        {
            return false;
        }

        var (baseId, _) = LMSupplyOptionsBase.SplitQualifier(modelIdOrAlias);
        resolvedId = baseId;

        if (baseId.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            modelInfo = GetAutoModel();
            return true;
        }

        if (_userAliases.TryGetValue(baseId, out var targetId))
        {
            resolvedId = targetId;
            return TryResolveCataloged(targetId, out modelInfo);
        }

        return TryResolveCataloged(baseId, out modelInfo);
    }

    /// <summary>
    /// The candidate <c>auto</c> resolves to when a domain chooses by memory: the largest of
    /// <paramref name="largestFirst"/> that fits this host's VRAM budget, otherwise the smallest.
    /// </summary>
    protected TCandidate SelectLargestFitting<TCandidate>(IReadOnlyList<TCandidate> largestFirst)
        where TCandidate : IModelInfoBase, IModelMemoryInfo
    {
        var availableBytes = VramBudget.GetSelectionBytes(HardwareProfile.Current.GpuInfo);
        var selected = SelectLargestFitting(largestFirst, availableBytes, out var fits);
        Trace.TraceInformation(fits
            ? $"[{GetType().Name}] Auto-selected {selected.Id} for a VRAM budget of {availableBytes / (1024 * 1024)} MB"
            : $"[{GetType().Name}] Nothing fits a VRAM budget of {availableBytes / (1024 * 1024)} MB; auto-selected the smallest, {selected.Id}");
        return selected;
    }

    /// <summary>
    /// The first of <paramref name="largestFirst"/> whose estimated size fits <paramref name="availableBytes"/>,
    /// otherwise the last. Every candidate must carry size metadata: an unknown size estimates to zero, which fits
    /// any budget and would make the first candidate win on every host, so a candidate without it is reported as a
    /// catalog defect instead of being selected.
    /// </summary>
    internal static TCandidate SelectLargestFitting<TCandidate>(IReadOnlyList<TCandidate> largestFirst, long availableBytes, out bool fits)
        where TCandidate : IModelInfoBase, IModelMemoryInfo
    {
        ArgumentNullException.ThrowIfNull(largestFirst);
        if (largestFirst.Count == 0)
        {
            throw new ArgumentException("No auto-selection candidates.", nameof(largestFirst));
        }

        var sizes = largestFirst.Select(EstimatedSize).ToList();
        var unknown = largestFirst.Where((_, i) => sizes[i] <= 0).Select(c => c.Id).ToList();
        if (unknown.Count > 0)
        {
            throw new InvalidOperationException(
                $"Auto-selection candidates without size metadata: {string.Join(", ", unknown)}. Set their size or parameter count in the catalog.");
        }

        for (var i = 0; i < largestFirst.Count; i++)
        {
            if (sizes[i] <= availableBytes)
            {
                fits = true;
                return largestFirst[i];
            }
        }

        fits = false;
        return largestFirst[^1];
    }

    private static long EstimatedSize<TCandidate>(TCandidate candidate)
        where TCandidate : IModelMemoryInfo =>
        ModelMemoryEstimator.EstimateModelSizeBytes(candidate.ParameterCount, candidate.QuantizationType, candidate.EstimatedSizeBytes);

    /// <summary>
    /// Steps 3–6 of resolution: what is in the catalog, and nothing made up. The key comes before the id because it
    /// names exactly one model; an id or a short name that several models share answers with the first registered.
    /// </summary>
    private bool TryResolveCataloged(string modelIdOrAlias, out TModelInfo? modelInfo) =>
        _systemAliases.TryGetValue(modelIdOrAlias, out modelInfo!)
        || _modelsByKey.TryGetValue(modelIdOrAlias, out modelInfo!)
        || _modelsById.TryGetValue(modelIdOrAlias, out modelInfo!)
        || _modelsByShortName.TryGetValue(modelIdOrAlias, out modelInfo!);

    private bool TryResolveInternal(string modelIdOrAlias, out TModelInfo? modelInfo)
    {
        // 3-6. System alias, catalog key, full model ID, short name
        if (TryResolveCataloged(modelIdOrAlias, out modelInfo))
            return true;

        // 7. Local path
        if (IsLocalPath(modelIdOrAlias))
        {
            modelInfo = CreateFallbackModelInfo(modelIdOrAlias);
            return true;
        }

        // 8. HuggingFace repo pattern
        if (modelIdOrAlias.Contains('/'))
        {
            modelInfo = CreateFallbackModelInfo(modelIdOrAlias);
            return true;
        }

        modelInfo = default;
        return false;
    }

    /// <inheritdoc />
    public void RegisterAlias(string aliasName, string targetModelId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(aliasName);
        ArgumentException.ThrowIfNullOrWhiteSpace(targetModelId);

        if (_systemAliases.ContainsKey(aliasName)
            || aliasName.Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            throw new AliasConflictException(aliasName);
        }

        if (_userAliases.ContainsKey(targetModelId))
        {
            throw new AliasChainException(aliasName, targetModelId);
        }

        _userAliases[aliasName] = targetModelId;
        Trace.TraceInformation($"[ModelRegistry] Registered user alias '{aliasName}' -> '{targetModelId}'");
    }

    /// <summary>
    /// Gets the target of a user-defined alias, if one is registered under the name.
    /// Local* entry points use this to translate a user alias BEFORE format detection
    /// (gguf prefix, path checks), so detection runs against the target, not the alias.
    /// System aliases are not user aliases and return false.
    /// </summary>
    public bool TryGetUserAliasTarget(string aliasName, out string? targetModelId)
    {
        targetModelId = null;
        if (string.IsNullOrWhiteSpace(aliasName))
            return false;

        return _userAliases.TryGetValue(aliasName, out targetModelId);
    }

    /// <inheritdoc />
    public bool RemoveAlias(string aliasName)
    {
        if (string.IsNullOrWhiteSpace(aliasName))
            return false;

        if (_systemAliases.ContainsKey(aliasName))
            return false;

        return _userAliases.TryRemove(aliasName, out _);
    }

    /// <inheritdoc />
    public IReadOnlyList<AliasInfo> GetAliases()
    {
        var result = new List<AliasInfo>();
        result.Add(new AliasInfo("auto", "(hardware-adaptive)", AliasKind.System));

        // The key, not the id: aliases of models that share an id would otherwise all name the same target.
        foreach (var (name, model) in _systemAliases)
            result.Add(new AliasInfo(name, model.CatalogKey, AliasKind.System));

        foreach (var (name, targetId) in _userAliases)
            result.Add(new AliasInfo(name, targetId, AliasKind.User));

        return result;
    }

    /// <inheritdoc />
    public IReadOnlyList<TModelInfo> GetAvailableModels() => _allModels.AsReadOnly();

    /// <summary>
    /// Returns the model info for the "auto" alias, which selects a model based on hardware capabilities.
    /// </summary>
    protected abstract TModelInfo GetAutoModel();

    /// <summary>
    /// Creates a fallback model info for an unknown model ID (e.g., a HuggingFace repo or local path).
    /// </summary>
    protected abstract TModelInfo CreateFallbackModelInfo(string modelId);

    private static bool IsLocalPath(string value)
    {
        return value.Contains('\\')
            || value.Contains(":/")
            || value.Contains(":\\")
            || value.StartsWith('.')
            || value.StartsWith('/');
    }
}
