using AwesomeAssertions;
using LMSupply.Exceptions;

namespace LMSupply.Core.Tests.Registry;

// Test doubles (non-file-local so they can be used in public method signatures)
internal sealed record TestModelInfo : IModelInfoBase
{
    public required string Id { get; init; }
    public required string AliasName { get; init; }
    public string? Description { get; init; }

    // What tells the models of one repository apart; null when the id names one model.
    public string? Variant { get; init; }
    public ModelTier? Tier { get; init; }
    public string CatalogKey => Variant is null ? Id : $"{Id}:{Variant}";
}

internal sealed class TestModelRegistry : ModelRegistryBase<TestModelInfo>
{
    private readonly IReadOnlyDictionary<string, string>? _retired;

    public TestModelRegistry(IEnumerable<TestModelInfo> systemModels, IReadOnlyDictionary<string, string>? retired = null)
        : base(systemModels)
    {
        _retired = retired;
    }

    protected override IReadOnlyDictionary<string, string> RetiredAliases => _retired ?? base.RetiredAliases;

    protected override TestModelInfo GetAutoModel()
        => new() { Id = "auto/model", AliasName = "auto", Description = "Auto-selected" };

    protected override TestModelInfo CreateFallbackModelInfo(string modelId)
        => new() { Id = modelId, AliasName = modelId, Description = null };
}

public class ModelRegistryBaseTests
{
    private static TestModelRegistry CreateRegistry()
    {
        var models = new[]
        {
            new TestModelInfo { Id = "org/model-a", AliasName = "default", Description = "Default model" },
            new TestModelInfo { Id = "org/model-b", AliasName = "fast", Description = "Fast model" },
            new TestModelInfo { Id = "org/model-c", AliasName = "quality", Description = "Quality model" },
        };
        return new TestModelRegistry(models);
    }

    // --- System alias resolution ---

    [Theory]
    [InlineData("default", "org/model-a")]
    [InlineData("fast", "org/model-b")]
    [InlineData("quality", "org/model-c")]
    public void Resolve_SystemAlias_ReturnsCorrectModel(string alias, string expectedId)
    {
        var registry = CreateRegistry();
        var result = registry.Resolve(alias);
        result.Id.Should().Be(expectedId);
    }

    [Fact]
    public void Resolve_Auto_ReturnsAutoModel()
    {
        var registry = CreateRegistry();
        var result = registry.Resolve("auto");
        result.Id.Should().Be("auto/model");
    }

    [Theory]
    [InlineData("DEFAULT")]
    [InlineData("Default")]
    [InlineData("FAST")]
    public void Resolve_CaseInsensitive(string alias)
    {
        var registry = CreateRegistry();
        var result = registry.Resolve(alias);
        result.Should().NotBeNull();
    }

    // --- Full ID and short name resolution ---

    [Fact]
    public void Resolve_FullModelId_ReturnsModel()
    {
        var registry = CreateRegistry();
        var result = registry.Resolve("org/model-a");
        result.Id.Should().Be("org/model-a");
    }

    [Fact]
    public void Resolve_ShortName_ReturnsModel()
    {
        var registry = CreateRegistry();
        var result = registry.Resolve("model-b");
        result.Id.Should().Be("org/model-b");
    }

    // --- HuggingFace repo fallback ---

    [Fact]
    public void Resolve_UnknownHFRepo_CreatesFallback()
    {
        var registry = CreateRegistry();
        var result = registry.Resolve("unknown-org/unknown-model");
        result.Id.Should().Be("unknown-org/unknown-model");
    }

    // --- Not found ---

    [Fact]
    public void Resolve_UnknownNonRepoString_ThrowsModelNotFound()
    {
        var registry = CreateRegistry();
        var act = () => registry.Resolve("nonexistent");
        act.Should().Throw<ModelNotFoundException>();
    }

    // --- TryResolve ---

    [Fact]
    public void TryResolve_KnownAlias_ReturnsTrue()
    {
        var registry = CreateRegistry();
        registry.TryResolve("default", out var info).Should().BeTrue();
        info!.Id.Should().Be("org/model-a");
    }

    [Fact]
    public void TryResolve_Unknown_ReturnsFalse()
    {
        var registry = CreateRegistry();
        registry.TryResolve("nonexistent", out var info).Should().BeFalse();
        info.Should().BeNull();
    }

    // --- User alias registration ---

    [Fact]
    public void RegisterAlias_NewAlias_ResolvesCorrectly()
    {
        var registry = CreateRegistry();
        registry.RegisterAlias("my-model", "org/model-b");
        var result = registry.Resolve("my-model");
        result.Id.Should().Be("org/model-b");
    }

    [Fact]
    public void RegisterAlias_TargetingSystemAlias_ResolvesCorrectly()
    {
        var registry = CreateRegistry();
        registry.RegisterAlias("my-default", "default");
        var result = registry.Resolve("my-default");
        result.Id.Should().Be("org/model-a");
    }

    [Fact]
    public void RegisterAlias_ConflictsWithSystemAlias_Throws()
    {
        var registry = CreateRegistry();
        var act = () => registry.RegisterAlias("default", "org/model-b");
        act.Should().Throw<AliasConflictException>()
            .Which.AliasName.Should().Be("default");
    }

    [Fact]
    public void RegisterAlias_ConflictsWithAuto_Throws()
    {
        var registry = CreateRegistry();
        var act = () => registry.RegisterAlias("auto", "org/model-b");
        act.Should().Throw<AliasConflictException>();
    }

    [Fact]
    public void RegisterAlias_TargetingUserAlias_ThrowsChainException()
    {
        var registry = CreateRegistry();
        registry.RegisterAlias("alias-a", "org/model-a");
        var act = () => registry.RegisterAlias("alias-b", "alias-a");
        act.Should().Throw<AliasChainException>()
            .Which.TargetAlias.Should().Be("alias-a");
    }

    // --- RemoveAlias ---

    [Fact]
    public void RemoveAlias_ExistingUserAlias_ReturnsTrue()
    {
        var registry = CreateRegistry();
        registry.RegisterAlias("my-model", "org/model-a");
        registry.RemoveAlias("my-model").Should().BeTrue();
        registry.TryResolve("my-model", out _).Should().BeFalse();
    }

    [Fact]
    public void RemoveAlias_NonExistent_ReturnsFalse()
    {
        var registry = CreateRegistry();
        registry.RemoveAlias("nonexistent").Should().BeFalse();
    }

    [Fact]
    public void RemoveAlias_SystemAlias_ReturnsFalse()
    {
        var registry = CreateRegistry();
        registry.RemoveAlias("default").Should().BeFalse();
    }

    // --- GetAliases ---

    [Fact]
    public void GetAliases_ReturnsSystemAndUserAliases()
    {
        var registry = CreateRegistry();
        registry.RegisterAlias("my-model", "org/model-b");

        var aliases = registry.GetAliases();
        aliases.Should().Contain(a => a.Name == "default" && a.Kind == AliasKind.System);
        aliases.Should().Contain(a => a.Name == "fast" && a.Kind == AliasKind.System);
        aliases.Should().Contain(a => a.Name == "quality" && a.Kind == AliasKind.System);
        aliases.Should().Contain(a => a.Name == "auto" && a.Kind == AliasKind.System);
        aliases.Should().Contain(a => a.Name == "my-model" && a.Kind == AliasKind.User);
    }

    // --- GetAvailableModels ---

    [Fact]
    public void GetAvailableModels_ReturnsAllSystemModels()
    {
        var registry = CreateRegistry();
        var models = registry.GetAvailableModels();
        models.Should().HaveCount(3);
        models.Select(m => m.Id).Should().Contain("org/model-a");
    }

    // --- Several models in one repository ---

    // "org/voices" holds two models, and the first of them is registered again under its own name; "org/single" holds
    // one model under two aliases.
    private static TestModelRegistry CreateSharedRepositoryRegistry() => new(
    [
        new TestModelInfo { Id = "org/voices", AliasName = "default", Variant = "en/amy" },
        new TestModelInfo { Id = "org/voices", AliasName = "british", Variant = "en/alan" },
        new TestModelInfo { Id = "org/voices", AliasName = "amy", Variant = "en/amy" },
        new TestModelInfo { Id = "org/single", AliasName = "fast" },
        new TestModelInfo { Id = "org/single", AliasName = "small" },
    ]);

    [Fact]
    public void GetAvailableModels_ListsEveryModelOfOneRepository_AndAModelUnderTwoAliasesOnce()
    {
        var models = CreateSharedRepositoryRegistry().GetAvailableModels();

        models.Select(m => m.AliasName).Should().Equal("default", "british", "fast");
        models.Select(m => m.CatalogKey).Should().Equal("org/voices:en/amy", "org/voices:en/alan", "org/single");
    }

    [Fact]
    public void Resolve_CatalogKey_ReturnsTheModelItNames()
    {
        var registry = CreateSharedRepositoryRegistry();

        registry.Resolve("org/voices:en/alan").AliasName.Should().Be("british");
        registry.Resolve("ORG/Voices:EN/Alan").AliasName.Should().Be("british");
        registry.GetAvailableModels().Should().AllSatisfy(m => registry.Resolve(m.CatalogKey).Should().BeSameAs(m));
    }

    [Theory]
    [InlineData("org/voices")]
    [InlineData("voices")]
    public void Resolve_IdOrShortNameSeveralModelsShare_ReturnsTheFirstRegistered(string idOrShortName)
    {
        var registry = CreateSharedRepositoryRegistry();

        registry.Resolve(idOrShortName).AliasName.Should().Be("default");
    }

    [Fact]
    public void TryResolveCatalog_CatalogKey_IsWhatTheCatalogKnows()
    {
        var registry = CreateSharedRepositoryRegistry();

        registry.TryResolveCatalog("org/voices:en/alan", out var known, out var knownId).Should().BeTrue();
        known!.AliasName.Should().Be("british");
        knownId.Should().Be("org/voices:en/alan");

        // A variant the catalog has no entry for is not answered with a neighbour from the same repository.
        registry.TryResolveCatalog("org/voices:en/nobody", out var unknown, out var unknownId).Should().BeFalse();
        unknown.Should().BeNull();
        unknownId.Should().Be("org/voices:en/nobody");
        registry.Resolve("org/voices:en/nobody").Should().Be(
            new TestModelInfo { Id = "org/voices:en/nobody", AliasName = "org/voices:en/nobody" }, "that is the fallback entry");
    }

    [Fact]
    public void RegisterAlias_TargetingCatalogKey_ResolvesTheModelItNames()
    {
        var registry = CreateSharedRepositoryRegistry();
        registry.RegisterAlias("my-voice", "org/voices:en/alan");

        registry.Resolve("my-voice").AliasName.Should().Be("british");
    }

    [Fact]
    public void GetAliases_NamesTheModelOfEachSystemAliasByItsCatalogKey()
    {
        var aliases = CreateSharedRepositoryRegistry().GetAliases();

        aliases.Should().Contain(new AliasInfo("default", "org/voices:en/amy", AliasKind.System));
        aliases.Should().Contain(new AliasInfo("british", "org/voices:en/alan", AliasKind.System));
        aliases.Should().Contain(new AliasInfo("amy", "org/voices:en/amy", AliasKind.System));
        aliases.Should().Contain(new AliasInfo("small", "org/single", AliasKind.System));
    }

    // --- Edge cases ---

    [Fact]
    public void Resolve_NullOrEmpty_ThrowsOrReturnsFalse()
    {
        var registry = CreateRegistry();
        registry.TryResolve("", out _).Should().BeFalse();
        registry.TryResolve(null!, out _).Should().BeFalse();
    }

    [Fact]
    public void RegisterAlias_OverwriteExistingUserAlias_Updates()
    {
        var registry = CreateRegistry();
        registry.RegisterAlias("my-model", "org/model-a");
        registry.RegisterAlias("my-model", "org/model-b");
        registry.Resolve("my-model").Id.Should().Be("org/model-b");
    }

    private static TestModelRegistry CreateRegistryWithRetiredName() => new(
        [new TestModelInfo { Id = "org/model-a", AliasName = "default", Description = "Default model" }],
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["old-name"] = "it is now 'default'" });

    [Fact]
    public void UserAlias_ToARetiredName_ResolvesNothingAndSaysWhatReplacedIt()
    {
        // A retired name loads nothing; a user alias pointing at one must not turn it into a fallback download.
        var registry = CreateRegistryWithRetiredName();
        registry.RegisterAlias("mine", "old-name");

        registry.TryResolve("mine", out _).Should().BeFalse();
        var act = () => registry.Resolve("mine");
        act.Should().Throw<ModelNotFoundException>().WithMessage("*'mine' points at 'old-name'*no longer an alias; it is now 'default'*");
        registry.DescribeRetiredAlias("mine").Should().Contain("'mine' points at 'old-name'").And.Contain("it is now 'default'");
    }

    [Fact]
    public void UserAlias_ToAnUnlistedName_StillResolvesToItsTarget()
    {
        var registry = CreateRegistryWithRetiredName();
        registry.RegisterAlias("mine", "org/unlisted");

        registry.Resolve("mine").Id.Should().Be("org/unlisted");
        registry.DescribeRetiredAlias("mine").Should().BeNull();
    }
}
