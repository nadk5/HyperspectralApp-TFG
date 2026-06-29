Add-Type -AssemblyName System.Drawing

$outDir = Join-Path (Get-Location) 'presentation_assets'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$W = 1600
$H = 900
$bmp = New-Object System.Drawing.Bitmap($W, $H)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::ClearTypeGridFit

function New-Color([string]$Hex) {
    return [System.Drawing.ColorTranslator]::FromHtml($Hex)
}

function New-Brush([string]$Hex) {
    return New-Object System.Drawing.SolidBrush((New-Color $Hex))
}

function New-Pen([string]$Hex, [float]$Width = 1) {
    return New-Object System.Drawing.Pen((New-Color $Hex), $Width)
}

function New-Font([float]$Size, [System.Drawing.FontStyle]$Style = [System.Drawing.FontStyle]::Regular) {
    return New-Object System.Drawing.Font('Segoe UI', $Size, $Style, [System.Drawing.GraphicsUnit]::Pixel)
}

function New-RoundRectPath([float]$X, [float]$Y, [float]$Width, [float]$Height, [float]$Radius) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $diameter = $Radius * 2
    $path.AddArc($X, $Y, $diameter, $diameter, 180, 90)
    $path.AddArc($X + $Width - $diameter, $Y, $diameter, $diameter, 270, 90)
    $path.AddArc($X + $Width - $diameter, $Y + $Height - $diameter, $diameter, $diameter, 0, 90)
    $path.AddArc($X, $Y + $Height - $diameter, $diameter, $diameter, 90, 90)
    $path.CloseFigure()
    return $path
}

function Draw-RoundRect([float]$X, [float]$Y, [float]$Width, [float]$Height, [float]$Radius, [string]$Fill, [string]$Stroke, [float]$StrokeWidth = 3) {
    $path = New-RoundRectPath $X $Y $Width $Height $Radius
    $fillBrush = New-Brush $Fill
    $strokePen = New-Pen $Stroke $StrokeWidth
    $script:g.FillPath($fillBrush, $path)
    $script:g.DrawPath($strokePen, $path)
    $fillBrush.Dispose()
    $strokePen.Dispose()
    $path.Dispose()
}

function Draw-TextBox([string]$Text, [float]$X, [float]$Y, [float]$Width, [float]$Height, [float]$Size, [string]$Color = '#24312f', [bool]$Bold = $false, [string]$Align = 'Near') {
    $style = if ($Bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
    $font = New-Font $Size $style
    $brush = New-Brush $Color
    $rect = New-Object System.Drawing.RectangleF($X, $Y, $Width, $Height)
    $format = New-Object System.Drawing.StringFormat
    $format.Alignment = [System.Drawing.StringAlignment]::$Align
    $format.LineAlignment = [System.Drawing.StringAlignment]::Near
    $format.Trimming = [System.Drawing.StringTrimming]::EllipsisWord
    $script:g.DrawString($Text, $font, $brush, $rect, $format)
    $format.Dispose()
    $brush.Dispose()
    $font.Dispose()
}

function Draw-Arrow([float]$X1, [float]$Y1, [float]$X2, [float]$Y2, [string]$Color = '#38524b') {
    $pen = New-Pen $Color 4
    $cap = New-Object System.Drawing.Drawing2D.AdjustableArrowCap(6, 8, $true)
    $pen.CustomEndCap = $cap
    $script:g.DrawLine($pen, $X1, $Y1, $X2, $Y2)
    $cap.Dispose()
    $pen.Dispose()
}

$g.Clear((New-Color '#f5f2ea'))
$bgBrush = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
    (New-Object System.Drawing.Point(0, 0)),
    (New-Object System.Drawing.Point($W, $H)),
    (New-Color '#e8f2ec'),
    (New-Color '#f7ead5')
)
$g.FillRectangle($bgBrush, 0, 0, $W, $H)
$bgBrush.Dispose()

Draw-TextBox 'Hyperspectral Facade Analysis App' 70 45 1460 70 48 '#21312e' $true
Draw-TextBox 'A research toolbox for turning hyperspectral facade images into masks, cleaned spectra, analyses, and shareable reports.' 74 118 1430 42 25 '#52645f'

Draw-RoundRect 70 215 420 370 28 '#ffffff' '#c4cec8' 3
Draw-TextBox 'Input' 105 250 330 36 25 '#21312e' $true
Draw-TextBox 'Hyperspectral cube + wavelengths' 105 293 330 32 20 '#52645f'

$topBrush = New-Brush '#dce7e2'
$leftBrush = New-Brush '#b5c8c1'
$rightBrush = New-Brush '#cad6d1'
$outline = New-Pen '#72847d' 2
$top = [System.Drawing.Point[]]@(
    (New-Object System.Drawing.Point(145, 405)),
    (New-Object System.Drawing.Point(280, 355)),
    (New-Object System.Drawing.Point(415, 405)),
    (New-Object System.Drawing.Point(280, 455))
)
$left = [System.Drawing.Point[]]@(
    (New-Object System.Drawing.Point(145, 405)),
    (New-Object System.Drawing.Point(280, 455)),
    (New-Object System.Drawing.Point(280, 585)),
    (New-Object System.Drawing.Point(145, 535))
)
$right = [System.Drawing.Point[]]@(
    (New-Object System.Drawing.Point(280, 455)),
    (New-Object System.Drawing.Point(415, 405)),
    (New-Object System.Drawing.Point(415, 535)),
    (New-Object System.Drawing.Point(280, 585))
)
$g.FillPolygon($topBrush, $top)
$g.DrawPolygon($outline, $top)
$g.FillPolygon($leftBrush, $left)
$g.DrawPolygon($outline, $left)
$g.FillPolygon($rightBrush, $right)
$g.DrawPolygon($outline, $right)
$g.FillRectangle((New-Brush '#2f6f9f'), 185, 480, 48, 70)
$g.FillRectangle((New-Brush '#2f7d4a'), 248, 470, 58, 88)
$g.FillRectangle((New-Brush '#c8792a'), 326, 490, 48, 60)
$topBrush.Dispose()
$leftBrush.Dispose()
$rightBrush.Dispose()
$outline.Dispose()

$cards = @(
    @{ X = 560; Y = 210; W = 310; H = 160; Color = '#2f7d4a'; Title = 'Define masks'; Body = "Select facade regions.`nSave reusable ROIs." },
    @{ X = 930; Y = 210; W = 335; H = 160; Color = '#c8792a'; Title = 'Clean spectra'; Body = "Detect/correct spikes.`nSave correction metadata." },
    @{ X = 560; Y = 435; W = 310; H = 160; Color = '#6b5b95'; Title = 'Cluster pixels'; Body = "Group similar spectra.`nFacade / glass / shadow." },
    @{ X = 930; Y = 435; W = 335; H = 160; Color = '#b94a48'; Title = 'Analyze'; Body = "Spectra and regions.`nProfiles and deviation maps." },
    @{ X = 1295; Y = 322; W = 255; H = 160; Color = '#2f8f83'; Title = 'Save reports'; Body = "Figures + tables.`nPDF report." }
)

foreach ($card in $cards) {
    Draw-RoundRect $card.X $card.Y $card.W $card.H 24 '#ffffff' $card.Color 4
    $dotBrush = New-Brush $card.Color
    $g.FillEllipse($dotBrush, ($card.X + 28), ($card.Y + 34), 42, 42)
    $dotBrush.Dispose()
    Draw-TextBox $card.Title ($card.X + 88) ($card.Y + 32) ($card.W - 110) 34 20 '#21312e' $true
    Draw-TextBox $card.Body ($card.X + 88) ($card.Y + 72) ($card.W - 112) 72 16 '#52645f'
}

Draw-Arrow 490 390 560 290
Draw-Arrow 870 290 930 290
Draw-Arrow 715 370 715 435
Draw-Arrow 870 515 930 515
Draw-Arrow 1265 515 1295 402

Draw-RoundRect 70 705 1475 120 28 '#ffffff' '#c4cec8' 2
Draw-TextBox 'What it enables' 105 733 360 36 25 '#21312e' $true
Draw-TextBox 'Facade material studies  -  window/shadow separation  -  spectral cleaning  -  region comparisons  -  reproducible analysis runs  -  presentation-ready reports' 105 775 1370 34 20 '#52645f'

$pngPath = Join-Path $outDir '00_app_introduction_capabilities_final.png'
$jpgPath = Join-Path $outDir '00_app_introduction_capabilities_final.jpg'
$bmp.Save($pngPath, [System.Drawing.Imaging.ImageFormat]::Png)

$jpgEncoder = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object { $_.MimeType -eq 'image/jpeg' }
$params = New-Object System.Drawing.Imaging.EncoderParameters(1)
$params.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter([System.Drawing.Imaging.Encoder]::Quality, 94L)
$bmp.Save($jpgPath, $jpgEncoder, $params)
$params.Dispose()

$g.Dispose()
$bmp.Dispose()

Get-Item $pngPath, $jpgPath | Select-Object FullName, Length | Format-Table -AutoSize
