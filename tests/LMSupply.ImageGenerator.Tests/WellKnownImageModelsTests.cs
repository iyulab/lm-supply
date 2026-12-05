using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.ImageGenerator.Models;

namespace LMSupply.ImageGenerator.Tests;

public class WellKnownImageModelsTests
{
    // ===== New registry tests =====

    [Theory]
    [InlineData("default")]
    [InlineData("lcm-dreamshaper-v7")]
    [InlineData("auto")]
    public void Resolve_WithKnownAlias_ReturnsModelWithEveryPreset(string alias)
    {
        var result = ImageGeneratorModelRegistry.Default.Resolve(alias);

        result.ModelId.Should().Be("TheyCallMeHex/LCM-Dreamshaper-V7-ONNX");
        result.Presets.Keys.Should().BeEquivalentTo(Enum.GetValues<ImageGenerationPreset>());
    }

    [Theory]
    [InlineData("fast", "ImageGenerationPreset.Fast")]
    [InlineData("quality", "ImageGenerationPreset.Quality")]
    public void Resolve_WithRetiredAlias_LoadsNothingAndSaysWhatReplacedIt(string alias, string hint)
    {
        var act = () => ImageGeneratorModelRegistry.Default.Resolve(alias);

        act.Should().Throw<ModelNotFoundException>().WithMessage($"*'{alias}' is no longer an alias*{hint}*");
    }

    [Fact]
    public void Presets_OfTheDefaultModel_GoFromFewerToMoreSteps()
    {
        var presets = ImageGeneratorModelRegistry.Default.Resolve("default").Presets;

        presets[ImageGenerationPreset.Fast].Should().Be(new ImageGenerationSettings(2, 1.0f));
        presets[ImageGenerationPreset.Balanced].Should().Be(new ImageGenerationSettings(4, 1.0f));
        presets[ImageGenerationPreset.Quality].Should().Be(new ImageGenerationSettings(8, 1.5f));
    }

    [Fact]
    public void Presets_CannotBeChangedThroughTheSharedInstance()
    {
        // Every model info of LCM-Dreamshaper-V7 shares one presets instance; a write through a cast would change them all.
        var presets = (IDictionary<ImageGenerationPreset, ImageGenerationSettings>)ImageGeneratorModels.Default.Presets;

        var act = () => presets[ImageGenerationPreset.Fast] = new ImageGenerationSettings(50, 9f);

        act.Should().Throw<NotSupportedException>();
    }

    [Theory]
    [InlineData("Default")]
    [InlineData("DEFAULT")]
    [InlineData("LCM-Dreamshaper-V7")]
    public void Resolve_CaseInsensitive_ReturnsModelInfo(string alias)
    {
        // Act
        var result = ImageGeneratorModelRegistry.Default.Resolve(alias);

        // Assert
        result.Should().NotBeNull();
        result.ModelId.Should().NotBeNullOrEmpty();
    }

    [Theory]
    [InlineData("owner/model-name")]
    [InlineData("TheyCallMeHex/SomeOther-Model")]
    public void Resolve_WithUnknownRepoId_CreatesFallback(string repoId)
    {
        // Act
        var result = ImageGeneratorModelRegistry.Default.Resolve(repoId);

        // Assert
        result.ModelId.Should().Be(repoId);
        result.Presets.Should().BeSameAs(ImageGeneratorModels.LcmDreamshaperV7.Presets);
    }

    [Fact]
    public void Resolve_WithUnknownAlias_ThrowsModelNotFoundException()
    {
        // Act & Assert
        var act = () => ImageGeneratorModelRegistry.Default.Resolve("unknown-alias");

        act.Should().Throw<ModelNotFoundException>()
            .WithMessage("*unknown-alias*not found*");
    }

    [Fact]
    public void TryResolve_WithAutoAlias_IsTheDefaultModel()
    {
        var result = ImageGeneratorModelRegistry.Default.TryResolve("auto", out var modelInfo);

        result.Should().BeTrue();
        modelInfo!.AliasName.Should().Be("auto");
        modelInfo.ModelId.Should().Be(ImageGeneratorModels.Default.ModelId);
        modelInfo.Presets.Should().BeSameAs(ImageGeneratorModels.Default.Presets);
    }

    [Fact]
    public void GetAliases_ContainsStandardAliases()
    {
        // Act
        var aliases = ImageGeneratorModelRegistry.Default.GetAliases();

        // Assert
        var aliasNames = aliases.Select(a => a.Name).ToList();
        aliasNames.Should().Contain("auto");
        aliasNames.Should().Contain("default");
        aliasNames.Should().Contain("lcm-dreamshaper-v7");
        aliasNames.Should().Contain("lcm-ssd-1b");
        aliasNames.Should().NotContain(["fast", "quality"]);
    }

    [Fact]
    public void GetAvailableModels_ReturnsRegisteredModels()
    {
        // Act
        var models = ImageGeneratorModelRegistry.Default.GetAvailableModels();

        // Assert
        models.Select(m => m.ModelId).Distinct().Should().Equal("TheyCallMeHex/LCM-Dreamshaper-V7-ONNX", "segmind/LCM-SSD-1B-onnx");
    }

    [Fact]
    public void RegisterAlias_ShouldCreateNewMapping()
    {
        // Arrange
        var registry = new ImageGeneratorModelRegistry(ImageGeneratorModels.All);

        // Act
        registry.RegisterAlias("my-gen", "TheyCallMeHex/LCM-Dreamshaper-V7-ONNX");
        var result = registry.TryResolve("my-gen", out var model);

        // Assert
        result.Should().BeTrue();
        model!.ModelId.Should().Be("TheyCallMeHex/LCM-Dreamshaper-V7-ONNX");
    }

    [Fact]
    public void DefaultModels_All_ShouldContainAllModels()
    {
        // Assert
        ImageGeneratorModels.All.Should().Equal(ImageGeneratorModels.LcmDreamshaperV7, ImageGeneratorModels.LcmDreamshaperV7Direct, ImageGeneratorModels.LcmSsd1B);
    }

    [Fact]
    public void DefaultModels_Default_ShouldBeLcmDreamshaperV7()
    {
        // Assert
        ImageGeneratorModels.Default.Should().Be(ImageGeneratorModels.LcmDreamshaperV7);
    }

    [Fact]
    public void LocalImageGenerator_Registry_ShouldExposeRegistry()
    {
        // Act
        var registry = LocalImageGenerator.Registry;

        // Assert
        registry.Should().NotBeNull();
        registry.Should().BeOfType<ImageGeneratorModelRegistry>();
    }

    [Fact]
    public void ToModelDefinition_ConvertsCorrectly()
    {
        // Arrange
        var info = ImageGeneratorModels.LcmDreamshaperV7;

        // Act
        var def = ImageGeneratorModelRegistry.ToModelDefinition(info);

        // Assert
        def.RepoId.Should().Be(info.ModelId);
        def.FriendlyName.Should().Be(info.ModelName);
        def.Presets.Should().BeSameAs(info.Presets);
    }

    [Theory]
    [InlineData("default", true)]
    [InlineData("lcm-dreamshaper-v7", true)]
    [InlineData("fast", false)]
    [InlineData("quality", false)]
    [InlineData("unknown-model", false)]
    [InlineData("owner/repo", false)]
    public void GetAliases_ContainsAlias_ReturnsExpected(string input, bool expected)
    {
        var isAlias = ImageGeneratorModelRegistry.Default
            .GetAliases()
            .Any(a => string.Equals(a.Name, input, StringComparison.OrdinalIgnoreCase));

        isAlias.Should().Be(expected);
    }
}
