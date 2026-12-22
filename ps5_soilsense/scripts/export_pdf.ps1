# PowerPoint: save a .pptx as PDF, check that no text is taller than its box, optionally save slide images.
param([string]$Pptx, [string]$Pdf, [string]$PngDir = "")
$ErrorActionPreference = "Stop"
$app = New-Object -ComObject PowerPoint.Application
try {
    $deck = $app.Presentations.Open($Pptx, $true, $false, $false)
    foreach ($s in $deck.Slides) {
        foreach ($sh in $s.Shapes) {
            if ($sh.HasTextFrame -and $sh.TextFrame.HasText) {
                $over = $sh.TextFrame.TextRange.BoundHeight + $sh.TextFrame.MarginTop + $sh.TextFrame.MarginBottom - $sh.Height
                if ($over -gt 3) { Write-Output ("OVERFLOW slide {0} shape '{1}' by {2:N0} pt" -f $s.SlideIndex, $sh.Name, $over) }
                if ($sh.Left + $sh.Width -gt $deck.PageSetup.SlideWidth + 1 -or $sh.Top + $sh.Height -gt $deck.PageSetup.SlideHeight + 1) {
                    Write-Output ("OFFSLIDE slide {0} shape '{1}'" -f $s.SlideIndex, $sh.Name)
                }
            }
        }
    }
    $deck.SaveAs($Pdf, 32)
    if ($PngDir) { New-Item -ItemType Directory -Force $PngDir | Out-Null; $deck.Export($PngDir, "PNG", 1280, 720) }
    Write-Output ("SLIDES {0}" -f $deck.Slides.Count)
    $deck.Close()
} finally {
    if ($app.Presentations.Count -eq 0) { $app.Quit() }
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}
