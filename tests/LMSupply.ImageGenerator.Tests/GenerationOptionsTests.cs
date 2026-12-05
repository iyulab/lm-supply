using AwesomeAssertions;

namespace LMSupply.ImageGenerator.Tests;

public class GenerationOptionsTests
{
    [Fact]
    public void Validate_WithDefaultOptions_Succeeds()
    {
        // Arrange
        var options = new ImageGenerationOptions();

        // Act & Assert
        var act = () => options.Validate();
        act.Should().NotThrow();
    }

    [Theory]
    [InlineData(512, 512)]
    [InlineData(768, 768)]
    [InlineData(1024, 1024)]
    [InlineData(512, 768)]
    public void Validate_WithValidDimensions_Succeeds(int width, int height)
    {
        // Arrange
        var options = new ImageGenerationOptions
        {
            Width = width,
            Height = height
        };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().NotThrow();
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(-512)]
    public void Validate_WithInvalidWidth_ThrowsException(int width)
    {
        // Arrange
        var options = new ImageGenerationOptions { Width = width };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().Throw<ArgumentException>().WithParameterName("Width");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(-512)]
    public void Validate_WithInvalidHeight_ThrowsException(int height)
    {
        // Arrange
        var options = new ImageGenerationOptions { Height = height };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().Throw<ArgumentException>().WithParameterName("Height");
    }

    [Theory]
    [InlineData(511)]
    [InlineData(513)]
    [InlineData(100)]
    public void Validate_WithNonMultipleOf8Width_ThrowsException(int width)
    {
        // Arrange
        var options = new ImageGenerationOptions { Width = width };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().Throw<ArgumentException>().WithParameterName("Width");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(51)]
    [InlineData(-1)]
    public void Validate_WithInvalidSteps_ThrowsException(int steps)
    {
        // Arrange
        var options = new ImageGenerationOptions { Steps = steps };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().Throw<ArgumentException>().WithParameterName("Steps");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(50)]
    public void Validate_WithValidSteps_Succeeds(int steps)
    {
        // Arrange
        var options = new ImageGenerationOptions { Steps = steps };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().NotThrow();
    }

    [Fact]
    public void Validate_WithNegativeGuidanceScale_ThrowsException()
    {
        // Arrange
        var options = new ImageGenerationOptions { GuidanceScale = -1.0f };

        // Act & Assert
        var act = () => options.Validate();
        act.Should().Throw<ArgumentException>().WithParameterName("GuidanceScale");
    }

    [Fact]
    public void Defaults_LeaveStepsAndGuidanceToThePreset()
    {
        var options = new ImageGenerationOptions();

        options.Preset.Should().Be(ImageGenerationPreset.Balanced);
        options.Steps.Should().BeNull();
        options.GuidanceScale.Should().BeNull();
    }

    private static readonly Dictionary<ImageGenerationPreset, ImageGenerationSettings> Presets = new()
    {
        [ImageGenerationPreset.Fast] = new(2, 1.0f),
        [ImageGenerationPreset.Balanced] = new(4, 1.0f),
        [ImageGenerationPreset.Quality] = new(8, 1.5f),
    };

    [Theory]
    [InlineData(ImageGenerationPreset.Fast, 2, 1.0f)]
    [InlineData(ImageGenerationPreset.Balanced, 4, 1.0f)]
    [InlineData(ImageGenerationPreset.Quality, 8, 1.5f)]
    public void Resolve_WithNothingGiven_TakesThePresetsValues(ImageGenerationPreset preset, int steps, float guidance)
    {
        new ImageGenerationOptions { Preset = preset }.Resolve(Presets)
            .Should().Be(new ImageGenerationSettings(steps, guidance));
    }

    [Fact]
    public void Resolve_WithStepsOrGuidanceGiven_KeepsWhatWasGiven()
    {
        new ImageGenerationOptions { Preset = ImageGenerationPreset.Quality, Steps = 3 }.Resolve(Presets)
            .Should().Be(new ImageGenerationSettings(3, 1.5f));
        new ImageGenerationOptions { Preset = ImageGenerationPreset.Fast, GuidanceScale = 2.5f }.Resolve(Presets)
            .Should().Be(new ImageGenerationSettings(2, 2.5f));
    }

    [Fact]
    public void Resolve_WithGuidanceZeroGiven_KeepsZero()
    {
        // 0 is a value the caller chose, not "unset": it is not replaced by the preset's guidance.
        new ImageGenerationOptions { Preset = ImageGenerationPreset.Quality, GuidanceScale = 0f }.Resolve(Presets)
            .GuidanceScale.Should().Be(0f);
    }

    [Fact]
    public void Validate_WithAnUndefinedPreset_ThrowsException()
    {
        var act = () => new ImageGenerationOptions { Preset = (ImageGenerationPreset)7 }.Validate();

        act.Should().Throw<ArgumentException>().WithParameterName("Preset");
    }

    [Fact]
    public void WithSeed_CreatesNewInstanceWithSeed()
    {
        // Arrange
        var original = new ImageGenerationOptions
        {
            Width = 768,
            Height = 768,
            Preset = ImageGenerationPreset.Quality,
            Steps = 4,
            GuidanceScale = 1.5f,
            NegativePrompt = "blurry"
        };

        // Act
        var withSeed = original.WithSeed(42);

        // Assert
        withSeed.Seed.Should().Be(42);
        withSeed.Width.Should().Be(768);
        withSeed.Height.Should().Be(768);
        withSeed.Preset.Should().Be(ImageGenerationPreset.Quality);
        withSeed.Steps.Should().Be(4);
        withSeed.GuidanceScale.Should().Be(1.5f);
        withSeed.NegativePrompt.Should().Be("blurry");
    }

    [Fact]
    public void WithSeed_DoesNotModifyOriginal()
    {
        // Arrange
        var original = new ImageGenerationOptions { Seed = 100 };

        // Act
        _ = original.WithSeed(42);

        // Assert
        original.Seed.Should().Be(100);
    }
}
