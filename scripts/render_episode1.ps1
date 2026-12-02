$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$outputDir = Join-Path $repo "result\episode1"
$work = Join-Path $env:TEMP ("skyreels_episode1_" + [Guid]::NewGuid().ToString("N"))
$ffmpegCommand = Get-Command "ffmpeg.exe" -ErrorAction SilentlyContinue
if ($ffmpegCommand) {
    $ffmpeg = $ffmpegCommand.Source
} else {
    throw "ffmpeg.exe must be available on PATH to render Episode 1."
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $work "frames") | Out-Null

Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Speech

function Say([string]$text, [string]$path) {
    $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $speaker.Rate = -3
    $speaker.Volume = 100
    $englishVoice = $speaker.GetInstalledVoices() |
        Where-Object { $_.VoiceInfo.Culture.Name -eq "en-US" } |
        Select-Object -First 1
    if ($englishVoice) {
        $speaker.SelectVoice($englishVoice.VoiceInfo.Name)
    }
    $speaker.SetOutputToWaveFile($path)
    $speaker.Speak($text)
    $speaker.SetOutputToNull()
    $speaker.Dispose()
}

Say "Hello! I am Milo. Hello!" (Join-Path $work "hello.wav")
Say "Red. Yellow. Blue." (Join-Path $work "colors.wav")
Say "Let us go and meet new friends!" (Join-Path $work "friends.wav")

$W = 960
$H = 540
$fps = 24
$count = 30 * $fps
$frameDir = Join-Path $work "frames"

function B([string]$hex) {
    New-Object System.Drawing.SolidBrush([System.Drawing.ColorTranslator]::FromHtml($hex))
}
function P([string]$hex, [int]$width) {
    New-Object System.Drawing.Pen([System.Drawing.ColorTranslator]::FromHtml($hex), $width)
}

for ($i = 0; $i -lt $count; $i++) {
    $t = $i / $fps
    $bmp = New-Object System.Drawing.Bitmap($W, $H)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias

    $sky = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
        (New-Object System.Drawing.Point(0, 0)),
        (New-Object System.Drawing.Point(0, $H)),
        [System.Drawing.Color]::FromArgb(255, 190, 230, 255),
        [System.Drawing.Color]::FromArgb(255, 255, 246, 205)
    )
    $g.FillRectangle($sky, 0, 0, $W, $H)
    $g.FillEllipse((B "#FFD86C"), 748, [int](108 - 35 * [Math]::Min(1, $t / 8)), 84, 84)
    $g.FillEllipse((B "#FFF1B3"), 764, [int](124 - 35 * [Math]::Min(1, $t / 8)), 52, 52)

    foreach ($cx in @(80, 430, 700)) {
        $g.FillEllipse((B "#FFFFFF"), $cx, 72, 68, 24)
        $g.FillEllipse((B "#FFFFFF"), $cx + 28, 58, 68, 36)
        $g.FillEllipse((B "#FFFFFF"), $cx + 72, 72, 54, 24)
    }

    $rainbow = @("#ECA6A6", "#F2C96D", "#F4EB84", "#91D6A1", "#82C4EA", "#ADA1DD")
    for ($r = 0; $r -lt $rainbow.Count; $r++) {
        $q = 65 + $r * 9
        $g.DrawArc((P $rainbow[$r] 7), 660 - $q, 150 - $q, $q * 2, $q * 2, 180, 180)
    }

    $g.FillRectangle((B "#78C66F"), 0, 260, $W, 280)
    $g.FillEllipse((B "#8AD27B"), -60, 235, 430, 150)
    $g.FillEllipse((B "#83C970"), 420, 245, 600, 150)

    # Wooden classroom treehouse
    $g.FillRectangle((B "#A96E43"), 90, 180, 190, 220)
    $g.FillRectangle((B "#C78B54"), 105, 195, 160, 205)
    $g.FillPolygon((B "#765035"), @(
        (New-Object System.Drawing.Point(65, 195)),
        (New-Object System.Drawing.Point(185, 98)),
        (New-Object System.Drawing.Point(305, 195))
    ))
    $g.FillRectangle((B "#E1B36E"), 125, 220, 58, 180)
    $g.FillEllipse((B "#6B4A32"), 152, 246, 42, 42)
    $g.FillRectangle((B "#755033"), 120, 205, 68, 12)
    $g.FillRectangle((B "#755033"), 200, 205, 52, 12)
    $g.FillEllipse((B "#629E54"), 38, 105, 115, 135)
    $g.FillEllipse((B "#75AF63"), 125, 82, 145, 145)
    $g.FillEllipse((B "#70A45D"), 248, 118, 110, 118)

    # Flowers
    $flowerColors = @("#FF91AD", "#F6BF55", "#AAA2E4", "#FFFFFF")
    for ($n = 0; $n -lt 30; $n++) {
        $fx = ($n * 67 + 31) % 950
        $fy = 350 + (($n * 53) % 145)
        $fc = $flowerColors[$n % $flowerColors.Count]
        $g.FillEllipse((B $fc), $fx - 7, $fy - 7, 14, 14)
        $g.FillEllipse((B "#FFE58A"), $fx - 3, $fy - 3, 6, 6)
        $g.DrawLine((P "#4B964D" 2), $fx, $fy + 6, $fx, $fy + 20)
    }

    # Colorful path
    $g.FillPolygon((B "#E9C886"), @(
        (New-Object System.Drawing.Point(500, 540)),
        (New-Object System.Drawing.Point(610, 540)),
        (New-Object System.Drawing.Point(570, 410)),
        (New-Object System.Drawing.Point(540, 410))
    ))
    $pathColors = @("#F29A9A", "#F5C96D", "#9ECFED", "#A9DAA2", "#D1ACE0")
    for ($k = 0; $k -lt 7; $k++) {
        $yy = 425 + $k * 16
        $xx = 548 - $k * 2
        $g.FillEllipse((B $pathColors[$k % 5]), $xx, $yy, 20, 10)
    }

    # Forest entrance
    $g.FillEllipse((B "#3F8150"), 820, 250, 180, 230)
    $g.FillEllipse((B "#4E9658"), 720, 290, 170, 190)

    $miloX = 250
    $miloY = 315
    if ($t -ge 20) {
        $p = [Math]::Min(1, ($t - 20) / 10)
        $p = $p * $p * (3 - 2 * $p)
        $miloX = [int](250 + 300 * $p)
        $miloY = [int](315 + 65 * $p)
    }

    # Milo
    $tail = [Math]::Sin($t * 4) * 4
    $g.FillEllipse((B "#5E9F58"), $miloX - 43, $miloY + 82, 86, 18)
    $g.FillEllipse((B "#C96A20"), $miloX - 82, $miloY + 22 + $tail, 58, 38)
    $g.FillEllipse((B "#F3A84D"), $miloX - 76, $miloY + 24 + $tail, 36, 25)
    $g.FillEllipse((B "#E88A2D"), $miloX - 38, $miloY + 18, 76, 82)
    $g.FillEllipse((B "#F49A35"), $miloX - 48, $miloY - 43, 96, 96)
    $g.FillPolygon((B "#E88A2D"), @([System.Drawing.Point]::new([int]($miloX - 43), [int]($miloY - 31)), [System.Drawing.Point]::new([int]($miloX - 58), [int]($miloY - 76)), [System.Drawing.Point]::new([int]($miloX - 17), [int]($miloY - 46))))
    $g.FillPolygon((B "#E88A2D"), @([System.Drawing.Point]::new([int]($miloX + 43), [int]($miloY - 31)), [System.Drawing.Point]::new([int]($miloX + 58), [int]($miloY - 76)), [System.Drawing.Point]::new([int]($miloX + 17), [int]($miloY - 46))))
    $g.FillPolygon((B "#FFC7A2"), @([System.Drawing.Point]::new([int]($miloX - 40), [int]($miloY - 38)), [System.Drawing.Point]::new([int]($miloX - 50), [int]($miloY - 63)), [System.Drawing.Point]::new([int]($miloX - 25), [int]($miloY - 44))))
    $g.FillPolygon((B "#FFC7A2"), @([System.Drawing.Point]::new([int]($miloX + 40), [int]($miloY - 38)), [System.Drawing.Point]::new([int]($miloX + 50), [int]($miloY - 63)), [System.Drawing.Point]::new([int]($miloX + 25), [int]($miloY - 44))))
    $g.FillEllipse((B "#2D2A28"), $miloX - 24, $miloY - 15, 10, 12)
    $g.FillEllipse((B "#2D2A28"), $miloX + 14, $miloY - 15, 10, 12)
    $g.FillEllipse((B "#FFF1DE"), $miloX - 18, $miloY + 5, 36, 26)
    $g.FillEllipse((B "#2D2A28"), $miloX - 5, $miloY + 7, 10, 7)
    $g.DrawArc((P "#663C32" 2), $miloX - 12, $miloY + 12, 24, 16, 20, 140)
    $g.FillEllipse((B "#4D77C8"), $miloX - 40, $miloY + 14, 80, 18)
    $g.FillPolygon((B "#3F68B5"), @([System.Drawing.Point]::new([int]($miloX + 18), [int]($miloY + 24)), [System.Drawing.Point]::new([int]($miloX + 48), [int]($miloY + 52)), [System.Drawing.Point]::new([int]($miloX + 25), [int]($miloY + 57)), [System.Drawing.Point]::new([int]($miloX + 8), [int]($miloY + 30))))
    $g.FillEllipse((B "#55A85A"), $miloX - 50, $miloY + 25, 25, 50)

    $g.FillEllipse((B "#C96A20"), $miloX - 28, $miloY + 82, 19, 29)
    $g.FillEllipse((B "#C96A20"), $miloX + 9, $miloY + 82, 19, 29)
    $wave = if ($t -lt 8) { [Math]::Sin($t * 5) * 8 } else { 0 }
    $g.FillEllipse((B "#E88A2D"), $miloX - 55, $miloY + 38 + [int]$wave, 18, 42)
    $g.FillEllipse((B "#E88A2D"), $miloX + 37, $miloY + 38, 18, 42)

    if ($t -ge 8 -and $t -lt 20) {
        # Apple
        $g.FillEllipse((B "#E63C48"), 420, 322, 42, 48)
        $g.FillEllipse((B "#F05256"), 437, 322, 42, 48)
        $g.DrawLine((P "#4E8D45" 4), 438, 322, 446, 305)
        $g.FillEllipse((B "#66A956"), 446, 302, 18, 10)
        if ($t -ge 8 -and $t -lt 12) { $g.DrawEllipse((P "#FF4B55" 7), 410, 312, 80, 68) }

        # Sun
        $g.FillEllipse((B "#F8C94A"), 510, 185, 70, 70)
        for ($q = 0; $q -lt 12; $q++) {
            $ang = $q * [Math]::PI / 6
            $gx = 545 + [Math]::Cos($ang) * 46
            $gy = 220 + [Math]::Sin($ang) * 46
            $g.DrawLine((P "#F1B93D" 5), 545, 220, $gx, $gy)
        }
        if ($t -ge 12 -and $t -lt 16) { $g.DrawEllipse((P "#FFD84B" 7), 500, 175, 90, 90) }

        # Butterfly
        $g.FillEllipse((B "#5A9DE2"), 645, 300, 28, 38)
        $g.FillEllipse((B "#79B4EE"), 670, 300, 28, 38)
        $g.FillEllipse((B "#2F64A3"), 658, 310, 8, 34)
        if ($t -ge 16 -and $t -lt 20) { $g.DrawEllipse((P "#77BDF2" 7), 638, 292, 70, 54) }
    }

    $text = ""
    $textColor = "#FFFFFF"
    if ($t -lt 8) { $text = "HELLO"; $textColor = "#FFFFFF" }
    elseif ($t -lt 12) { $text = "RED"; $textColor = "#D83A45" }
    elseif ($t -lt 16) { $text = "YELLOW"; $textColor = "#E4B52C" }
    elseif ($t -lt 20) { $text = "BLUE"; $textColor = "#397FC2" }
    elseif ($t -ge 20) { $text = "NEW FRIENDS!"; $textColor = "#FFFFFF" }

    if ($text) {
        $big = New-Object System.Drawing.Font("Arial", 58, [System.Drawing.FontStyle]::Bold)
        $size = $g.MeasureString($text, $big)
        $tx = ($W - $size.Width) / 2
        $g.DrawString($text, $big, (B "#695A61"), $tx + 3, 27)
        $g.DrawString($text, $big, (B $textColor), $tx, 24)
        $big.Dispose()
    }

    $bmp.Save((Join-Path $frameDir ("frame_{0:D5}.jpg" -f $i)), [System.Drawing.Imaging.ImageFormat]::Jpeg)
    $g.Dispose()
    $bmp.Dispose()
    $sky.Dispose()
}

$silent = Join-Path $work "episode1_silent.mp4"
$music = Join-Path $work "music.wav"
$final = Join-Path $outputDir "episode1_greetings_colors.mp4"

& $ffmpeg -y -hide_banner -loglevel error -framerate $fps -i (Join-Path $frameDir "frame_%05d.jpg") -an -c:v libx264 -pix_fmt yuv420p -preset medium -crf 18 $silent
& $ffmpeg -y -hide_banner -loglevel error -f lavfi -i "sine=frequency=523.25:duration=30:sample_rate=44100" -f lavfi -i "sine=frequency=659.25:duration=30:sample_rate=44100" -f lavfi -i "sine=frequency=783.99:duration=30:sample_rate=44100" -filter_complex "[0:a][1:a][2:a]amix=inputs=3:duration=longest:weights='1 0.55 0.35'[a];[a]volume=0.025,lowpass=f=2200[aout]" -map "[aout]" -c:a pcm_s16le $music

$hello = Join-Path $work "hello.wav"
$colors = Join-Path $work "colors.wav"
$friends = Join-Path $work "friends.wav"
& $ffmpeg -y -hide_banner -loglevel error -i $silent -i $hello -i $colors -i $friends -i $music -filter_complex "[1:a]adelay=500|500,apad,atrim=duration=8[hello];[2:a]adelay=8500|8500,apad,atrim=duration=12[colors];[3:a]adelay=20500|20500,apad,atrim=duration=10[friends];[4:a]volume=0.7[music];[hello][colors][friends][music]amix=inputs=4:duration=longest:weights='2 2 2 1',dynaudnorm=f=150:g=15,apad,atrim=duration=30[aout]" -map 0:v -map "[aout]" -c:v copy -c:a aac -b:a 192k -t 30 $final

Write-Output $final
