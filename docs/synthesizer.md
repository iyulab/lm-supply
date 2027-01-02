# LMSupply.Synthesizer

Text-to-speech synthesis using VITS/Piper and Supertonic models with ONNX Runtime.

English text is spoken out of the box. Every voice in the catalog was trained on eSpeak NG phonemes, and for the
English voices the package writes those phonemes itself, with a built-in English phonemizer — a pronunciation dictionary
and letter-to-sound rules, in pure .NET, offline, with no extra download (see [English text](#english-text)). Spoken by
each English voice and transcribed by Whisper, a set of ordinary sentences, sentences with figures and sentences with
words the dictionary does not have reads back at a word error rate of 1-8% (at most 3% on the plain sentences and
figures; most errors are unusual names spelled another way).

Korean text is spoken too, through a built-in Korean phonemizer: the rules of the standard pronunciation over the
spelling, also in pure .NET with no download (see [Korean text](#korean-text)). Spoken by the Korean voice and
transcribed by Whisper, sentences that were not used to tune it read back at a character error rate of 1% for prose and 7%
for sentences full of numbers. The larger `supertonic` voice is clearer still (see
[The multilingual voice](#the-multilingual-voice)).

The Chinese voice speaks phonemes (`SynthesizePhonemesAsync`), or text through an `IPhonemizer` you set; given text
alone it throws `NotSupportedException` — it never speaks text as noise.

## Quick Start

```csharp
using LMSupply.Synthesizer;

// Load the default model (English US LJSpeech, public domain)
var synthesizer = await LocalSynthesizer.LoadAsync("default");

var result = await synthesizer.SynthesizeAsync("The weather is beautiful today.");
Console.WriteLine($"Duration: {result.DurationSeconds:F2}s");
Console.WriteLine($"Real-time factor: {result.RealTimeFactor:F1}x");

// Save as WAV file
await File.WriteAllBytesAsync("output.wav", result.ToWavBytes());
```

For Chinese, pass phonemes or set a phonemizer — see [Phonemes and phonemizers](#phonemes-and-phonemizers).

## Installation

```bash
dotnet add package LMSupply.Synthesizer
```

## Features

- **VITS Models**: High-quality neural TTS using Piper voices
- **The voice's own contract**: phoneme ids, inference defaults, sample rate and speaker count are read from the voice's config
- **English and Korean text out of the box**: built-in phonemizers that write each voice's own phonemes
- **Phoneme input and a phonemizer seam**: pass phonemes, or plug in the text-to-phoneme step a voice needs
- **Multiple Languages**: English and Korean (text and phonemes), Chinese (phonemes, or text through your phonemizer), and 31 languages as text with `supertonic`
- **Fast Inference**: Optimized ONNX models for real-time synthesis
- **Streaming**: Generate audio sentence by sentence
- **Multiple Formats**: WAV, raw PCM16, and float32 output
- **GPU Acceleration**: CUDA and CoreML support

## Available Models

| Alias | Voice | Language | Sample Rate | Size | Phonemes | Description |
|-------|-------|----------|-------------|------|----------|-------------|
| `default` | LJSpeech | en-US | 22050 Hz | ~64MB | `espeak` / `en` | US English female (public domain) |
| `lessac` | Lessac | en-US | 22050 Hz | ~64MB | `espeak` / `en-us` | High-quality US English female |
| `ryan` | Ryan | en-US | 16000 Hz | ~16MB | `espeak` / `en-us` | Fast US English male |
| `amy` | Amy | en-US | 22050 Hz | ~64MB | `espeak` / `en-us` | High-quality US English female |
| `british` | Semaine | en-GB | 22050 Hz | ~64MB | `espeak` / `en-gb-x-rp` | British English, four speakers |
| `korean` | KSS (medium) | ko-KR | 22050 Hz | ~63MB | `espeak` / `ko` | Korean female |
| `chinese` | Huayan | zh-CN | 22050 Hz | ~64MB | `espeak` / `cmn` | Mandarin Chinese female |
| `supertonic` | Supertonic 3 | 31 languages | 44100 Hz | ~401MB | `text` | Five female and five male speakers; the clearest Korean here, and several times slower than the others |

The Phonemes column is what each voice's config declares (`phoneme_type` / `espeak.voice`); a loaded model reports it
as `PhonemeScheme`. The five English voices speak text through the built-in English phonemizer and the Korean voice
through the built-in Korean one; the Chinese voice needs phonemes or a phonemizer of yours. `supertonic` reads text itself
(see [The multilingual voice](#the-multilingual-voice)).

## The multilingual voice

`supertonic` ([Supertonic 3](https://huggingface.co/Supertone/supertonic-3)) takes text in 31 languages and has ten
speakers. Use it where being understood matters more than speed, above all for Korean.

```csharp
await using var voice = await LocalSynthesizer.LoadAsync("supertonic");

var korean = await voice.SynthesizeAsync("1일 3회, 1회 30mg을 식후 30분에 복용합니다.");
var english = await voice.SynthesizeAsync(
    "The meeting starts at 9 and lasts 45 min.",
    new SynthesizeOptions { Language = "en", SpeakerId = 5 });
```

- **Language**: `SynthesizeOptions.Language` names it (`"ko"`, `"en-US"`). Unset, Korean and Japanese are told by their
  script, and anything else is read as text of no named language. Set it where you know it: units, fractions and ranges are
  written out in words only for Korean and English. In the other languages the model reads them as it can. A language it
  does not speak throws `NotSupportedException`. Korean and English were checked here; the others are the model card's claim.
- **Speakers**: `SpeakerId` 0-4 are the female voices F1-F5, 5-9 the male voices M1-M5.
- **Phonemes**: its phonemes are the text, so `SynthesizePhonemesAsync` takes sentences of text and says them without
  writing figures or units out.
- **Pieces**: sentences are said together up to 120 characters in Korean and 300 in other languages, and each piece is one
  streaming chunk. The pause between two pieces is part of the first one's samples.
- **`NoiseScale` and `NoiseWidth` do nothing** for it. The same text gives the same audio.

Measured on 64 Korean sentences of the kind printed on a medicine box (amounts, ages, hours), written out in words, spoken
on a CPU and transcribed by Whisper large-v3-turbo:

| | `korean` | `supertonic` |
|---|---|---|
| character error rate | 4.2% | 0.3% |
| sentences whose numbers were all heard | 94% | 100% |
| seconds of work per second of audio (i9-13900HX) | 0.03 | 0.2-0.6 |

It takes about 550 MB of memory in use. Its licence permits commercial use but not every use: read
[License](#license) first.

## English text

The built-in English phonemizer is used for a voice of the `espeak` type whose phonemizer voice is `en`, `en-us`,
`en-gb` or `en-gb-x-rp` (or, when the config names none, whose language is English), unless
`SynthesizerOptions.Phonemizer` is set. It runs in three steps:

1. **Reading the text.** Letters are folded to plain ASCII (`café` is read as `cafe`), the text is split into sentences
   at `. ? !` and pauses are kept at `, ; :` (and at dashes and brackets). Figures are read as words: whole numbers and
   decimals (`12.5` «twelve point five»), thousands separators (`2,500`), ordinals (`21st`), a four-digit number from
   1100 to 2099 as a year (`1999` «nineteen ninety nine», `2023` «twenty twenty three»), times of day (`4:30`, `7:00`
   «seven o'clock»), dollar amounts (`$3.50` «three dollars and fifty cents», `$5 million`), percentages and a leading
   minus. A small closed set of abbreviations is expanded: `Mr. Mrs. Ms. Dr. Prof. St. vs. No. Jr. Sr. Inc. Ltd. Co. etc.
   e.g. i.e.`; a word written in capitals is spelled out letter by letter unless the dictionary reads it as a word
   (`NASA`).
2. **Pronouncing each word.** A word is looked up in the [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict)
   (about 126,000 words), with its stress. A word it does not have is tried as a regular ending on a word it has
   (`-s`, `-'s`, `-ed`, `-ing`, `-ly`) and as two words written as one (`smartwatch`); anything else is read by the
   letter-to-sound rules of NRL Report 7948, corrected where the dictionary shows them wrong — a final i after a
   consonant is «ee» (`taxi`, `emoji`), a final ai is «eye» (`bonsai`), a doubled consonant is one sound, a gh after a
   consonant or between single vowels is a g (`Afghan`, `Callaghan`), an ough is said by the letter before it (`tough`,
   `dough`, `cough`, and otherwise `bough`), an ei is «eye» (`Beilman`), a stressed o is «oh» before one consonant
   and a vowel (`emoji`) and the o of «lot» before two (`accommodate`), a z after t is an s (`Horowitz`), a final s after a plural's vowel
   a z (`cities`), a ch before l, r, t or s a k (`Christ`), an unstressed short a, e or o is a schwa (one beginning the word: a schwa
   for a, «i» for e), an unstressed i before a vowel is «ee», and an unstressed diphthong keeps a secondary stress —
   with a stress
   rule of its own (a word of three syllables or more ending in a consonant and a, i or o is stressed on the syllable
   before the last: `agenda`, `origami`, `avocado`; one ending in -ica on the one before that: `harmonica`; a word of
   two syllables that starts with a prefix such as be-, re-, un-, dis- or ex- on its root: `unpaid`, `exceed` — but
   not where the letters after be-, de- or re- cannot begin a syllable, as in `beckon` or `dentist`), applied to
   the word without the endings that do not move the stress (`-s`, `-ed`, `-ing`, `-er`, `-ly`, `-ness`, `-ment`, ...).
   A word with two readings gets the dictionary's
   first one, whatever the sentence (`read` is always the present tense, `live` the verb); stress is each word's own,
   and the common function words (`the`, `of`, `to`, `a`, ...) are unstressed.
3. **Writing the voice's phonemes.** The dictionary is American. For `en-us` its phonemes are written directly, with
   the flapped t of «water». For the British-style `en` (the default voice) and `en-gb-x-rp` they are converted by rule:
   r is said only before a vowel (in the word, or at the start of the next one), vowels before a dropped r become long
   vowels or centring diphthongs («here» `hˈɪə`), the vowel of «lot» is told from the one of «father» by the spelling,
   and t, d and n keep the glide before a u («tune» `tjˈuːn`). What no rule can tell is left as American: the broad a of
   «bath» stays short.

Units, fractions, ranges and signs are said in words, see [Units, fractions and other signs](#units-fractions-and-other-signs).

Not handled, and read as the digits and letters they are written with: dates (`2024-01-05`, `5/1`) and Roman numerals in
Latin letters. Letters of other scripts are left out and [reported](#what-was-not-read).
Homographs are not told apart by the sentence, and names the dictionary lacks are only as good as letter-to-sound rules
are.

**Symbols the voice does not have.** The phonemizer writes only symbols the voice's own `phoneme_id_map` has an id for,
so `SynthesisResult.UnknownPhonemes` stays empty. Where a voice lacks a symbol, a fixed substitute is written: the ASCII
`g` for `ɡ`, `t` for the flap `ɾ`, `ə` for `ɚ` and for the reduced article vowel `ɐ`. Stress and length marks and pause
punctuation the voice lacks are left out. A voice that lacks any other phoneme of its accent is not guessed at: text for
it throws `NotSupportedException`, naming the missing symbols (every catalog voice has them all).

**Where the dictionary lives.** It is embedded in the `LMSupply.Synthesizer` assembly, gzip-compressed (about 0.9 MB
of the package; 3.6 MB uncompressed), so text works with no network and no cache, the moment the package is installed.
It is read on the first text a process speaks (a few hundred milliseconds) and then kept in memory (about 3 MB), shared
by every loaded voice.

**Licences.** The CMU Pronouncing Dictionary is © Carnegie Mellon University under a 2-clause BSD-style licence; its
licence text ships in the package (`licenses/cmudict/LICENSE` and `THIRD-PARTY-NOTICES.md`). The letter-to-sound rules
are from NRL Report 7948 (Naval Research Laboratory, 1976), in the public domain. No eSpeak NG code or data is used.

## Korean text

The built-in Korean phonemizer is used for a voice of the `espeak` type whose phonemizer voice is `ko` (or, when the
config names none, whose language is Korean), unless `SynthesizerOptions.Phonemizer` is set. It runs in three steps:

1. **Reading the text.** Hangul is read as written (decomposed jamo are composed first). The text is split into
   sentences at `. ? !` (and `…` and the full-width marks) and at line breaks, with pauses kept at `, ; :`. Figures are
   read as Sino-Korean numbers: `2026` «이천이십육» (said with the ㄴ the standard pronunciation inserts before a last
   육, «이천이심뉵»), `15000` «만오천», `1,234` with its separators, a decimal part
   (`3.14` «삼점일사»), a leading minus («마이너스») and a percent sign («퍼센트»); a number with a leading zero, or
   longer than 16 digits, is read digit by digit. Latin letters are spelled by their Korean names (`AI` «에이아이»).
   Units, fractions, ranges and signs are said in words, see
   [Units, fractions and other signs](#units-fractions-and-other-signs). Hanja and emoji are left out and
   [reported](#what-was-not-read).
2. **Pronouncing each word.** Within each word, the rules of the standard pronunciation that follow from the spelling:
   a final consonant carried over to a following vowel (한국어 «한구거»), the seven final sounds and the reduction of
   clusters (읽다 «익따»), aspiration with ㅎ (축하 «추카»), palatalization (같이 «가치»), tensing after a stop (국밥
   «국빱») and after a verb stem's cluster (앉고 «안꼬»), nasal assimilation (습니다 «씀니다», 국립 «궁닙»), liquid
   assimilation (신라 «실라»), and the vowels said otherwise than written (회의 «회이», 시계 «시게»).
3. **Writing the voice's phonemes.** The voice was trained on Korean as eSpeak NG writes it, so the symbols follow that
   notation, each kept because the voice is heard to say sentences better with it: ㅏ is `ɐ`, a tense consonant is the lax
   one with a hyphen (`k-`) and an aspirated one with an h (`kh`), ㄱ within a word is `q`, a lax ㄷ, ㅂ or ㅈ is voiced
   between voiced sounds, ㄹ is a tap before a vowel and `ɫ` at the end of a syllable, and every second syllable of a
   word, from the first, is stressed.

**How well it is understood.** 35 sentences (10 of prose, 25 with numbers) that were not used to choose the symbols were
spoken by the `korean` voice and transcribed by Whisper Large V3 Turbo. The character error rate was 1.1% for the prose
and 6.7% for the sentences with numbers; the same voice reading phonemes from eSpeak NG itself had 0.0% and 6.4%. Up to
0.148.0 the built-in phonemizer wrote other symbols and had 8.0% and 19.0%. In 64 sentences of dosage directions every
number was heard in about nine lines of ten. A transcriber also mishears, but do not rely on the voice alone where a
number must be heard exactly: show the text beside it.

Not handled: a figure is always read with the Sino-Korean numerals, also before a counter that takes the native ones
(`3시` is «삼시», not «세시»); what a word's pronunciation owes to its structure rather than its spelling — tensing
after the future ending (할 수 «할쑤») and in Sino-Korean compounds (갈등 «갈뜽»), ㄴ inserted in a compound (솜이불
«솜니불») — and the rules across the space between words. A word in Latin letters is spelled, not read as English.

The phonemizer writes only symbols the voice has; a voice that lacks one throws `NotSupportedException`, naming the
missing symbols (the catalog's Korean voice has them all). It is rules written for this package and contains no eSpeak NG
code or data.

## Units, fractions and other signs

Both built-in phonemizers say these in words. Full-width characters, one-character units (`㎎`, `㎡`, `℃`), both code points
of μ and the written-out fractions (`½`) are read like their plain forms.

| Written | English | Korean |
|---------|---------|--------|
| A unit after a number: `100 μg`, `5㎖`, `37.5℃`, `10㎡` | one hundred micrograms … | 백 마이크로그램 … |
| What it is taken per: `10 mg/kg/day` | ten milligrams per kilogram per day | 십 밀리그램 퍼 킬로그램 퍼 (day) |
| A fraction: `1/2`, `½`, `1 1/3` | a half … one and a third | 이분의 일 … 일과 삼분의 일 |
| A range: `1~2`, `5–10 mg`, `1-2 tablets`, `2020-2024` | one to two … | 일에서 이 … |
| An approximation: `~5 mg` | about five milligrams | 약 오 밀리그램 |
| A comparison with a number: `≥ 18`, `<0.05` | greater than or equal to eighteen … | 십팔 이상, 영점영오 미만 |
| `+ ± × ÷ = ≈ & @ % ‰ °` | plus, plus or minus, times … | 플러스, 플러스마이너스, 곱하기 … |
| An amount: `€5`, `₩5,000` (and `$5`) | five euros … | 오유로, 오천원 … |
| A Greek letter standing alone: `TNFα` | alpha | 알파 |
| A power: `10²`, `10⁻³` | ten squared, ten to the power of minus three | 십제곱, 십의 마이너스삼승 |

A unit is recognized by its exact symbol (`5 g` is grams, `5G` is not): weights, volumes, lengths, areas, moles, °C and °F,
calories, mmHg, hertz, decibels, watts, bytes, hours and minutes. Any other is read letter by letter.

What a sign means cannot always be told from the text, so these are rules, not understanding. `n/d` is a fraction where the
first number is the smaller, one digit long, and the second is 2–10 or 100; any other slash before a number is said as «slash»
(`120/80`, `CYP3A4/5`). A hyphen is a range where the second number is larger and something is counted after it; in a
telephone number, a date, a code or «Table 1-2» it is not heard.

## What was not read

`SynthesisResult.UnreadCharacters` (and `AudioChunk.UnreadCharacters`, for the sentence of the chunk) lists the characters
of the text a built-in phonemizer has no words for, each once:

```csharp
var result = await synthesizer.SynthesizeAsync("물 H₂O 그리고 漢字 😀");
if (!string.IsNullOrEmpty(result.UnreadCharacters))
    Console.WriteLine($"Not read aloud: {result.UnreadCharacters}");   // 漢字😀
```

Marks nobody reads aloud are not listed: quotation marks, brackets, bullets, dashes, and a slash between two words. It is
`null` when it is not known what was read, because phonemes were passed or `SynthesizerOptions.Phonemizer` is set.
`UnknownPhonemes` is another thing: the phonemes the voice has no id for.

## Phonemes and phonemizers

A Piper voice does not read letters. Its config (the `.onnx.json` next to the model) declares the phonemes it was
trained on and the id of each one, and the synthesizer encodes exactly that: the start symbol, a pad, every phoneme
followed by a pad, the end symbol. `ISynthesizerModel.PhonemeScheme` reports what the voice declares:

```csharp
PhonemeScheme scheme = synthesizer.PhonemeScheme;
Console.WriteLine(scheme.Type);      // "espeak": IPA as eSpeak NG writes it; or "text": the characters of the text
Console.WriteLine(scheme.Voice);     // the phonemizer voice the config names, e.g. "en", "en-us", "en-gb-x-rp"
Console.WriteLine(scheme.Language);  // e.g. "en-US"
```

### Phonemes as input

Phonemes are passed one string per sentence. In a string every Unicode code point is one phoneme — a space is a
phoneme, and so is the punctuation that ends a clause or the sentence (`, ; : . ? !`). Each sentence is synthesized on
its own.

```csharp
var result = await synthesizer.SynthesizePhonemesAsync(
[
    "ðə wˈɛðəɹ ɪz bjˈuːtifəl tədˈeɪ.",
    "ðə kwˈɪk bɹˈaʊn fˈɒks dʒˈʌmps ˌəʊvə ðə lˈeɪzi dˈɒɡ.",
]);

// Phonemes the voice has no id for are skipped, not guessed at
if (result.UnknownPhonemes.Length > 0)
    Console.WriteLine($"Skipped: {result.UnknownPhonemes}");
```

**Nothing to say.** Sentences the voice can say none of are dropped, and the rest is synthesized. A call of which *nothing* is left —
empty or white-space text, text in another language than the voice's whose characters the phonemizer drops (Japanese kana to a
Korean voice), phonemes the voice has no id for — throws an `ArgumentException` that names the voice, its language and the
dropped symbols (`SynthesizeToFileAsync` leaves no file behind), instead of returning a result with no audio that would pass
for success. A voice of a single speaker ignores `SynthesizeOptions.SpeakerId`, as Piper does; a multi-speaker voice rejects an id
outside `0 … speakers − 1`.

### Text through a phonemizer

`IPhonemizer` is the text-to-phoneme step. It is given the text and the voice's `PhonemeScheme`, and returns the
phonemes in the same form `SynthesizePhonemesAsync` takes. Set it when loading the model:

```csharp
var options = new SynthesizerOptions { Phonemizer = new LexiconPhonemizer() };
var synthesizer = await LocalSynthesizer.LoadAsync("default", options);

var result = await synthesizer.SynthesizeAsync("Hello world.");

// A phonemizer backed by a pronunciation lexicon. A real one covers the language: a G2P model, or eSpeak NG itself.
public sealed class LexiconPhonemizer : IPhonemizer
{
    private static readonly Dictionary<string, string> Lexicon = new(StringComparer.OrdinalIgnoreCase)
    {
        ["hello"] = "həlˈəʊ",
        ["world"] = "wˈɜːld",
    };

    public ValueTask<IReadOnlyList<string>> PhonemizeAsync(
        string text, PhonemeScheme scheme, CancellationToken cancellationToken = default)
    {
        if (scheme.Type != "espeak")
            throw new NotSupportedException($"This lexicon holds eSpeak NG phonemes, not '{scheme.Type}'.");

        // One string per sentence; the full stop that ends the sentence is its last phoneme.
        var sentences = new List<string>();
        foreach (var sentence in text.Split('.', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var words = sentence.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            sentences.Add(string.Join(" ", words.Select(word => Lexicon[word])) + ".");
        }

        return new(sentences);
    }
}
```

A phonemizer you set is used for every voice, the English and Korean ones included. Without one:

| The voice | `SynthesizeAsync(text)` |
|-----------|-------------------------|
| `espeak`, English (`default`, `lessac`, `ryan`, `amy`, `british`) | Works, through the built-in English phonemizer ([English text](#english-text)). |
| `espeak`, Korean (`korean`) | Works, through the built-in Korean phonemizer ([Korean text](#korean-text)). |
| `text` | Works. The phonemes are the characters of the text, lower-cased and decomposed (NFD), as one sentence. |
| `espeak`, another language (`chinese`) | Throws `NotSupportedException`, naming the voice's phoneme type and language. No audio is returned. |

## API Usage

The examples below pass phonemes, which every voice takes; for an English or the Korean voice, or with a phonemizer set, the text
methods (`SynthesizeAsync`, `SynthesizeToFileAsync`, `SynthesizeToStreamAsync`, `SynthesizeStreamingAsync`) work the
same way.

### Basic Synthesis

```csharp
// Synthesize and get result
var result = await synthesizer.SynthesizePhonemesAsync(["həlˈəʊ, wˈɜːld!"]);

// Access audio samples (float32, range -1.0 to 1.0)
float[] samples = result.AudioSamples;
int sampleRate = result.SampleRate;

// Get as byte arrays
byte[] wavBytes = result.ToWavBytes();      // WAV file format
byte[] pcmBytes = result.ToPcm16Bytes();    // Raw 16-bit PCM
```

### Save to File

```csharp
// Text, for an English voice or with a phonemizer set: save directly to WAV file
await synthesizer.SynthesizeToFileAsync("Hello, world!", "output.wav");
```

### Write to Stream

```csharp
// Text, for an English voice or with a phonemizer set
using var stream = new MemoryStream();
await synthesizer.SynthesizeToStreamAsync("Hello, world!", stream);

// With specific format
var options = new SynthesizeOptions { OutputFormat = AudioFormat.RawPcm16 };
await synthesizer.SynthesizeToStreamAsync("Hello, world!", stream, options);
```

### Streaming Synthesis

```csharp
// Get audio chunks as they're generated: one per sentence
string[] sentences = ["ðə wˈɛðəɹ ɪz bjˈuːtifəl tədˈeɪ.", "ðə kwˈɪk bɹˈaʊn fˈɒks dʒˈʌmps ˌəʊvə ðə lˈeɪzi dˈɒɡ."];
await foreach (var chunk in synthesizer.SynthesizePhonemesStreamingAsync(sentences))
{
    Console.WriteLine($"Chunk {chunk.Index}: {chunk.DurationSeconds:F2}s, Final: {chunk.IsFinal}");

    // Process chunk.Samples as needed
    ProcessAudioChunk(chunk.Samples, chunk.SampleRate);
}
```

### Synthesis Options

```csharp
var options = new SynthesizeOptions
{
    Speed = 1.2f,           // Faster speech (1.0 = the voice's own pace)
    SpeakerId = 0,          // Speaker ID for multi-speaker voices (0 up to the voice's speaker count)
    NoiseScale = 0.667f,    // Variability/expressiveness; unset = the voice's own default
    NoiseWidth = 0.8f,      // Duration variability; unset = the voice's own default
    OutputFormat = AudioFormat.Wav
};

var result = await synthesizer.SynthesizePhonemesAsync(["həlˈəʊ!"], options);
```

`NoiseScale` and `NoiseWidth` are `null` by default, which means the values the voice's config declares
(`inference.noise_scale`, `inference.noise_w`) — the default voice declares a noise width of 0.333, not Piper's general
0.8. `Speed` divides the length scale the config declares.

### Model Configuration

```csharp
var options = new SynthesizerOptions
{
    Provider = ExecutionProvider.Cuda,  // Use GPU
    CacheDirectory = "/custom/cache",   // Custom cache location of the voice (the native ONNX Runtime is not in it — see below)
    ThreadCount = 4,                    // CPU threads
    DisableAutoDownload = false,        // true: load only from the cache, throw if a file is missing
    Phonemizer = null                   // the text-to-phoneme step, for voices that need one
};

var synthesizer = await LocalSynthesizer.LoadAsync("amy", options);
```

`CacheDirectory` moves the voice's files. The native ONNX Runtime package (about 160 MB for the CPU package) is provisioned
once per host into the library's runtime cache, which only the `LMSUPPLY_CACHE_DIR` environment variable relocates (or
`RuntimeManagerOptions.RuntimeDirectory` / `Configure`, for a host that ships its own runtime). A host that confines
the library's writes to one folder sets both.

### Before a download

A host that asks before downloading reads what a load would fetch, without loading or downloading anything:

```csharp
var artifacts = new SynthesizerArtifacts(new SynthesizerOptions { Provider = ExecutionProvider.Cpu });
if (!await artifacts.IsAvailableOfflineAsync("amy"))
{
    var remaining = await artifacts.GetRemainingDownloadAsync("amy");   // ModelBytes, RuntimeBytes, TotalBytes
    // ... after the user agrees:
    await artifacts.DownloadAsync("amy", progress);                      // the voice and the ONNX Runtime
}
```

`LocalSynthesizer.GetDownloadSizeBytesAsync`, `GetRemainingDownloadBytesAsync`, `IsModelDownloadedAsync`, `DownloadModelAsync`
and `DeleteModel` answer for the voice's model and config alone, at the lengths the repository lists. The catalog's voices
share one repository, each in a folder of its own: `DeleteModel` deletes that voice's files and keeps the others.

## Working with Results

### SynthesisResult

```csharp
var result = await synthesizer.SynthesizePhonemesAsync(["həlˈəʊ, wˈɜːld!"]);

// Audio data
float[] samples = result.AudioSamples;  // Raw float samples
int sampleRate = result.SampleRate;     // e.g., 22050
int channels = result.Channels;         // 1 (mono)

// Duration info
double duration = result.DurationSeconds;

// Performance metrics
Console.WriteLine($"Processing Time: {result.InferenceTimeMs:F0}ms");
Console.WriteLine($"Real-time Factor: {result.RealTimeFactor:F1}x");  // >1 = faster than real-time

// What was synthesized
Console.WriteLine($"Text: {result.Text}");                              // null when phonemes were passed
Console.WriteLine($"Phonemes: {string.Join(" | ", result.Phonemes)}");  // one string per sentence
Console.WriteLine($"Skipped: {result.UnknownPhonemes}");                // phonemes the voice has no id for
Console.WriteLine($"Not read: {result.UnreadCharacters}");              // characters of the text that were left out
```

### Audio Conversion

```csharp
// Convert to WAV file bytes
byte[] wavBytes = result.ToWavBytes();
await File.WriteAllBytesAsync("output.wav", wavBytes);

// Convert to 16-bit PCM
byte[] pcmBytes = result.ToPcm16Bytes();
```

### AudioChunk (Streaming)

```csharp
await foreach (var chunk in synthesizer.SynthesizePhonemesStreamingAsync(sentences))
{
    // Audio samples for this chunk
    float[] samples = chunk.Samples;
    int sampleRate = chunk.SampleRate;

    // Chunk metadata
    int index = chunk.Index;            // 0-based chunk index
    bool isFinal = chunk.IsFinal;       // True for last chunk
    double duration = chunk.DurationSeconds;
}
```

## Model Selection

### Query Available Models

```csharp
// List available aliases
foreach (var alias in LocalSynthesizer.GetAvailableModels())
{
    Console.WriteLine(alias);
}

// Every voice of the catalog, once each
foreach (var model in LocalSynthesizer.GetAllModels())
{
    Console.WriteLine($"{model.AliasName}: {model.DisplayName}");
    Console.WriteLine($"  Key: {model.CatalogKey}");
    Console.WriteLine($"  Language: {model.Language}");
    Console.WriteLine($"  Voice: {model.VoiceName}");
    Console.WriteLine($"  Sample Rate: {model.SampleRate} Hz");
}
```

`GetAvailableModels()` returns alias names, `auto` and the aliases you registered included. `GetAllModels()` returns the
eight voices of the table above.

### Load a Voice by Its Catalog Key

The catalog's Piper voices (all but `supertonic`) live in one HuggingFace repository, `rhasspy/piper-voices`, each in a folder of its own. Their
`Id` is therefore the same, and a voice is named by its `CatalogKey`: the repository id, `:` and the voice's folder
(`VoiceName`).

```csharp
// The Lessac voice by its key, which is what the alias "lessac" resolves to
var synthesizer = await LocalSynthesizer.LoadAsync("rhasspy/piper-voices:en/en_US/lessac/medium");

// The key of a voice picked from the catalog
var korean = LocalSynthesizer.GetAllModels().First(m => m.Language == "ko-KR");
var koreanSynthesizer = await LocalSynthesizer.LoadAsync(korean.CatalogKey);
```

The repository id on its own names no voice: `LoadAsync("rhasspy/piper-voices")` loads the first voice of the catalog,
which is the default one.

### Access Model Info

```csharp
var info = synthesizer.GetModelInfo();
Console.WriteLine($"Model: {info.DisplayName}");
Console.WriteLine($"Voice: {synthesizer.Voice}");
Console.WriteLine($"Sample Rate: {synthesizer.SampleRate} Hz");
Console.WriteLine($"Speakers: {info.NumSpeakers}");
```

A loaded model reports the sample rate and speaker count its config declares. Where a catalog entry says otherwise,
the config is used and `GetModelInfo()` returns the config's values.

## Audio Output Formats

| Format | Description | Use Case |
|--------|-------------|----------|
| `AudioFormat.Wav` | Standard WAV file (default) | File saving, playback |
| `AudioFormat.RawPcm16` | Raw 16-bit signed PCM | Streaming, audio APIs |
| `AudioFormat.RawFloat32` | Raw 32-bit float | Further processing |

## Performance Tips

### Model Selection

```csharp
// For real-time applications (fastest)
var realTime = await LocalSynthesizer.LoadAsync("ryan");

// For highest quality
var highQuality = await LocalSynthesizer.LoadAsync("amy");
```

### GPU Acceleration

```csharp
// Auto-detect best GPU
var auto = new SynthesizerOptions { Provider = ExecutionProvider.Auto };

// Force specific GPU backend
var cuda = new SynthesizerOptions { Provider = ExecutionProvider.Cuda };     // NVIDIA
var coreMl = new SynthesizerOptions { Provider = ExecutionProvider.CoreML };   // macOS
```

### Memory Management

```csharp
// Dispose when done
await using var synthesizer = await LocalSynthesizer.LoadAsync("default");
var result = await synthesizer.SynthesizePhonemesAsync(["həlˈəʊ!"]);

// Or explicit disposal
var other = await LocalSynthesizer.LoadAsync("default");
await other.DisposeAsync();
```

## Interface Reference

### ISynthesizerModel

```csharp
public interface ISynthesizerModel : IAsyncDisposable
{
    string ModelId { get; }
    bool IsGpuActive { get; }
    IReadOnlyList<string> ActiveProviders { get; }
    ExecutionProvider RequestedProvider { get; }
    long? EstimatedMemoryBytes { get; }
    string? Voice { get; }
    int SampleRate { get; }
    PhonemeScheme PhonemeScheme { get; }

    Task WarmupAsync(CancellationToken cancellationToken = default);
    SynthesizerModelInfo? GetModelInfo();

    // Text: through SynthesizerOptions.Phonemizer, or built in for a voice of the "text" type
    Task<SynthesisResult> SynthesizeAsync(string text, SynthesizeOptions? options = null, CancellationToken cancellationToken = default);
    Task SynthesizeToStreamAsync(string text, Stream outputStream, SynthesizeOptions? options = null, CancellationToken cancellationToken = default);
    Task SynthesizeToFileAsync(string text, string outputPath, SynthesizeOptions? options = null, CancellationToken cancellationToken = default);
    IAsyncEnumerable<AudioChunk> SynthesizeStreamingAsync(string text, SynthesizeOptions? options = null, CancellationToken cancellationToken = default);

    // Phonemes of the voice's scheme, one string per sentence
    Task<SynthesisResult> SynthesizePhonemesAsync(IReadOnlyList<string> sentences, SynthesizeOptions? options = null, CancellationToken cancellationToken = default);
    IAsyncEnumerable<AudioChunk> SynthesizePhonemesStreamingAsync(IReadOnlyList<string> sentences, SynthesizeOptions? options = null, CancellationToken cancellationToken = default);
}
```

### IPhonemizer

```csharp
public interface IPhonemizer
{
    ValueTask<IReadOnlyList<string>> PhonemizeAsync(
        string text, PhonemeScheme scheme, CancellationToken cancellationToken = default);
}
```

## License

Piper's code is MIT, but each voice is licensed by the recordings it was trained on — read `SynthesizerModelInfo.License`
before shipping a voice:

| Alias | Voice license (from the voice's model card) |
|-------|---------------------------------------------|
| `default` | Public domain (LJ Speech) |
| `lessac` | Blizzard 2013 Lessac research license (non-commercial) |
| `ryan` | CC BY-NC-SA 4.0 |
| `amy` | Unspecified |
| `british` | CC BY-NC-SA 4.0 |
| `korean` | CC BY-NC-SA 4.0 |
| `chinese` | Unknown |
| `supertonic` | OpenRAIL-M: commercial use is allowed, the uses in its Attachment A are not |

Attachment A of the `supertonic` licence rules out, among others, impersonating someone without their consent, spreading
generated content without saying that a machine made it, and **providing medical advice and interpreting medical results**.
You have to pass these restrictions on to your users. Whether your use is one of them is for you to settle:
[the licence](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE).

Until 0.88.0 every voice was labelled MIT, which was the engine's license, not the voice's.
