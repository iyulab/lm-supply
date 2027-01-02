using AwesomeAssertions;
using LMSupply;
using LMSupply.Exceptions;
using LMSupply.Synthesizer.Models;

namespace LMSupply.Synthesizer.Tests;

public class SynthesizerModelRegistryTests
{
    [Fact]
    public void Default_ReturnsSharedInstance()
    {
        // Act
        var instance1 = SynthesizerModelRegistry.Default;
        var instance2 = SynthesizerModelRegistry.Default;

        // Assert
        instance1.Should().BeSameAs(instance2);
    }

    [Theory]
    [InlineData("default")]
    [InlineData("ryan")]
    [InlineData("amy")]
    [InlineData("british")]
    [InlineData("korean")]
    [InlineData("chinese")]
    public void TryResolve_ReturnsModelByAlias(string alias)
    {
        // Act
        var found = SynthesizerModelRegistry.Default.TryResolve(alias, out var model);

        // Assert
        found.Should().BeTrue();
        model.Should().NotBeNull();
        model!.AliasName.Should().Be(alias);
    }

    // Every catalog voice lives in one repository, so the repository id names none of them. It answers with the first
    // registered, which is the default voice.
    [Fact]
    public void TryResolve_RepositoryId_ReturnsTheFirstVoiceOfTheCatalog()
    {
        // Act
        var found = SynthesizerModelRegistry.Default.TryResolve("rhasspy/piper-voices", out var model);

        // Assert
        found.Should().BeTrue();
        model.Should().Be(SynthesizerModels.EnUsLjSpeech);
    }

    [Theory]
    [InlineData("rhasspy/piper-voices:en/en_US/ljspeech/medium", "default")]
    [InlineData("rhasspy/piper-voices:en/en_US/lessac/medium", "lessac")]
    [InlineData("rhasspy/piper-voices:en/en_US/ryan/low", "ryan")]
    [InlineData("rhasspy/piper-voices:en/en_US/amy/medium", "amy")]
    [InlineData("rhasspy/piper-voices:en/en_GB/semaine/medium", "british")]
    [InlineData("rhasspy/piper-voices:ko/ko_KR/kss/medium", "korean")]
    [InlineData("rhasspy/piper-voices:zh/zh_CN/huayan/medium", "chinese")]
    public void TryResolve_CatalogKey_ReturnsThatVoice(string key, string alias)
    {
        // Act
        var found = SynthesizerModelRegistry.Default.TryResolve(key, out var model);
        var cataloged = SynthesizerModelRegistry.Default.TryResolveCatalog(key, out var catalogModel, out var resolvedId);

        // Assert
        found.Should().BeTrue();
        model!.AliasName.Should().Be(alias);
        model.CatalogKey.Should().Be(key);
        cataloged.Should().BeTrue();
        catalogModel.Should().Be(model);
        resolvedId.Should().Be(key);
    }

    // A folder the catalog has no voice for is not answered with another voice of the repository.
    [Fact]
    public void TryResolveCatalog_ReturnsFalseForVoiceTheCatalogDoesNotHave()
    {
        // Act
        var cataloged = SynthesizerModelRegistry.Default.TryResolveCatalog(
            "rhasspy/piper-voices:en/en_US/nobody/medium", out var model, out _);

        // Assert
        cataloged.Should().BeFalse();
        model.Should().BeNull();
    }

    [Fact]
    public void TryResolve_ReturnsFalseForUnknown()
    {
        // Act
        var found = SynthesizerModelRegistry.Default.TryResolve("unknown-model", out var model);

        // Assert
        found.Should().BeFalse();
        model.Should().BeNull();
    }

    [Fact]
    public void TryResolve_IsCaseInsensitive()
    {
        // Act
        var found1 = SynthesizerModelRegistry.Default.TryResolve("DEFAULT", out var model1);
        var found2 = SynthesizerModelRegistry.Default.TryResolve("Default", out var model2);
        var found3 = SynthesizerModelRegistry.Default.TryResolve("default", out var model3);

        // Assert
        found1.Should().BeTrue();
        found2.Should().BeTrue();
        found3.Should().BeTrue();
        model1.Should().BeEquivalentTo(model2);
        model2.Should().BeEquivalentTo(model3);
    }

    [Fact]
    public void GetAliases_ReturnsAllRegisteredAliases()
    {
        // Act
        var aliases = SynthesizerModelRegistry.Default.GetAliases();
        var aliasNames = aliases.Select(a => a.Name).ToList();

        // Assert
        aliasNames.Should().NotBeEmpty();
        aliasNames.Should().Contain("default");
        aliasNames.Should().Contain("ryan");
        aliasNames.Should().Contain("amy");
        aliasNames.Should().Contain("british");
        aliasNames.Should().Contain("korean");
        aliasNames.Should().NotContain("japanese");
        aliasNames.Should().Contain("chinese");
    }

    // The voices share a repository id, so an alias names its voice by the catalog key.
    [Fact]
    public void GetAliases_NamesTheVoiceOfEachAlias()
    {
        // Act
        var aliases = SynthesizerModelRegistry.Default.GetAliases();

        // Assert
        SynthesizerModels.All.Should().AllSatisfy(voice =>
            aliases.Should().Contain(new AliasInfo(voice.AliasName, voice.CatalogKey, AliasKind.System)));
    }

    [Fact]
    public void GetAvailableModels_ListsEveryVoice()
    {
        // Act
        var models = SynthesizerModelRegistry.Default.GetAvailableModels();

        // Assert
        models.Select(m => m.VoiceName).Should().Equal(
            "en/en_US/ljspeech/medium",
            "en/en_US/lessac/medium",
            "en/en_US/ryan/low",
            "en/en_US/amy/medium",
            "en/en_GB/semaine/medium",
            "ko/ko_KR/kss/medium",
            "zh/zh_CN/huayan/medium",
            null);
    }

    [Fact]
    public void Resolve_AutoAlias_ShouldReturnModel()
    {
        var model = SynthesizerModelRegistry.Default.Resolve("auto");

        model.Should().NotBeNull();
        model.AliasName.Should().Be("auto");
    }

    [Fact]
    public void Resolve_UnknownAlias_ShouldThrow()
    {
        var act = () => SynthesizerModelRegistry.Default.Resolve("nonexistent");

        act.Should().Throw<ModelNotFoundException>()
            .Where(e => e.ModelId == "nonexistent");
    }

    [Fact]
    public void RegisterAlias_ShouldBeResolvable()
    {
        var registry = new SynthesizerModelRegistry(SynthesizerModels.All);

        registry.RegisterAlias("my-voice", "rhasspy/piper-voices:ko/ko_KR/kss/medium");

        var model = registry.Resolve("my-voice");
        model.Should().Be(SynthesizerModels.KoKr);
    }

    [Fact]
    public void RegisterAlias_SystemAliasConflict_ShouldThrow()
    {
        var registry = new SynthesizerModelRegistry(SynthesizerModels.All);

        var act = () => registry.RegisterAlias("default", "rhasspy/piper-voices");

        act.Should().Throw<AliasConflictException>();
    }

    [Fact]
    public void LocalSynthesizer_Registry_ShouldExpose()
    {
        var registry = LocalSynthesizer.Registry;

        registry.Should().NotBeNull();
        registry.Should().BeAssignableTo<IModelRegistry<SynthesizerModelInfo>>();
    }
}

public class DefaultModelsTests
{
    // The default is the one voice an application may ship without a license review: LJ Speech is public domain.
    [Fact]
    public void EnUsLjSpeech_IsDefaultModel_AndPublicDomain()
    {
        SynthesizerModels.EnUsLjSpeech.AliasName.Should().Be("default");
        SynthesizerModels.EnUsLjSpeech.Language.Should().Be("en-US");
        SynthesizerModels.EnUsLjSpeech.VoiceName.Should().Be("en/en_US/ljspeech/medium");
        SynthesizerModels.EnUsLjSpeech.License.Should().Be("Public-Domain");
    }

    [Fact]
    public void EnUsLessac_KeepsItsVoiceUnderItsOwnAlias()
    {
        SynthesizerModels.EnUsLessac.AliasName.Should().Be("lessac");
        SynthesizerModels.EnUsLessac.VoiceName.Should().Be("en/en_US/lessac/medium");
    }

    // Piper's code is MIT; its voices are licensed by their recordings, and most are non-commercial. Every entry states the
    // voice's own license from its model card — none may fall back to the engine's.
    [Fact]
    public void NoVoiceIsLabelledWithTheEnginesLicense()
    {
        SynthesizerModels.All.Should().NotContain(m => m.License == "MIT");
    }

    [Fact]
    public void EnUsRyan_IsFastModel()
    {
        // Assert
        SynthesizerModels.EnUsRyan.AliasName.Should().Be("ryan");
        SynthesizerModels.EnUsRyan.Language.Should().Be("en-US");
        SynthesizerModels.EnUsRyan.SampleRate.Should().Be(16000);
    }

    [Fact]
    public void EnUsAmy_IsQualityModel()
    {
        // Assert
        SynthesizerModels.EnUsAmy.AliasName.Should().Be("amy");
        SynthesizerModels.EnUsAmy.Language.Should().Be("en-US");
        SynthesizerModels.EnUsAmy.SampleRate.Should().Be(22050);
    }

    [Fact]
    public void EnGbSemaine_IsBritishModel()
    {
        // Assert
        SynthesizerModels.EnGbSemaine.AliasName.Should().Be("british");
        SynthesizerModels.EnGbSemaine.Language.Should().Be("en-GB");
    }

    [Fact]
    public void KoKr_IsKoreanModel()
    {
        // Assert
        SynthesizerModels.KoKr.AliasName.Should().Be("korean");
        SynthesizerModels.KoKr.Language.Should().Be("ko-KR");
    }

    [Fact]
    public void ZhCn_IsChineseModel()
    {
        // Assert
        SynthesizerModels.ZhCn.AliasName.Should().Be("chinese");
        SynthesizerModels.ZhCn.Language.Should().Be("zh-CN");
    }

    [Fact]
    public void All_ContainsAllDefaultModels()
    {
        // Assert
        SynthesizerModels.All.Should().HaveCount(8);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.Supertonic);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.EnUsLjSpeech);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.EnUsLessac);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.EnUsRyan);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.EnUsAmy);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.EnGbSemaine);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.KoKr);
        SynthesizerModels.All.Should().Contain(SynthesizerModels.ZhCn);
    }

    [Fact]
    public void AllModels_HaveRequiredFields()
    {
        // Assert
        SynthesizerModels.All.Should().AllSatisfy(m =>
        {
            m.Id.Should().NotBeNullOrEmpty();
            m.AliasName.Should().NotBeNullOrEmpty();
            m.DisplayName.Should().NotBeNullOrEmpty();
            m.Architecture.Should().BeOneOf("VITS", "Supertonic");
            m.Language.Should().NotBeNullOrEmpty();
            if (m.Architecture == "VITS")
                m.VoiceName.Should().NotBeNullOrEmpty("the Piper voices share a repository");
            m.ModelFile.Should().NotBeNullOrEmpty();
            m.ConfigFile.Should().NotBeNullOrEmpty();
            m.SampleRate.Should().BeGreaterThan(0);
        });
    }

    [Fact]
    public void EveryVoice_HasItsOwnCatalogKey()
    {
        // Assert
        SynthesizerModels.All.Select(m => m.CatalogKey).Should().OnlyHaveUniqueItems();
        SynthesizerModels.EnUsLessac.CatalogKey.Should().Be("rhasspy/piper-voices:en/en_US/lessac/medium");
    }

    [Fact]
    public void EveryPiperVoice_IsInThePiperVoicesRepo()
    {
        // Assert
        SynthesizerModels.All.Where(m => m.Architecture == "VITS").Should().HaveCount(7).And.AllSatisfy(m =>
        {
            m.Id.Should().Be("rhasspy/piper-voices");
        });
    }
}

public class SynthesizerModelInfoTests
{
    [Fact]
    public void SynthesizerModelInfo_CanBeCreated()
    {
        // Act
        var info = new SynthesizerModelInfo
        {
            Id = "test/model",
            AliasName = "test",
            DisplayName = "Test Model",
            Architecture = "VITS",
            Language = "en-US",
            VoiceName = "test-voice",
            ModelFile = "custom.onnx",
            ConfigFile = "custom.json",
            NumSpeakers = 3,
            SampleRate = 44100
        };

        // Assert
        info.Id.Should().Be("test/model");
        info.CatalogKey.Should().Be("test/model:test-voice");
        info.AliasName.Should().Be("test");
        info.DisplayName.Should().Be("Test Model");
        info.VoiceName.Should().Be("test-voice");
        info.ModelFile.Should().Be("custom.onnx");
        info.ConfigFile.Should().Be("custom.json");
        info.NumSpeakers.Should().Be(3);
        info.SampleRate.Should().Be(44100);
    }

    [Fact]
    public void SynthesizerModelInfo_HasCorrectDefaults()
    {
        // Act - only required properties
        var info = new SynthesizerModelInfo
        {
            Id = "test",
            AliasName = "test",
            DisplayName = "Test"
        };

        // Assert
        info.Architecture.Should().Be("VITS");
        info.Language.Should().Be("en");
        info.VoiceName.Should().BeNull();
        info.CatalogKey.Should().Be("test", "a model at the root of its repository is named by the id alone");
        info.NumSpeakers.Should().Be(1);
        info.SampleRate.Should().Be(22050);
        info.ModelFile.Should().Be("model.onnx");
        info.ConfigFile.Should().Be("config.json");
        info.SizeBytes.Should().Be(0);
        info.Description.Should().BeNull();
        info.License.Should().BeNull("an entry nobody curated declares no licence");
    }
}
