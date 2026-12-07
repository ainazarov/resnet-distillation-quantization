param(
    [Parameter(Mandatory=$true)][string]$PptxPath,
    [Parameter(Mandatory=$true)][string]$PdfPath
)
$ErrorActionPreference = 'Stop'
$deckPath = (Resolve-Path -LiteralPath $PptxPath).Path
$destination = [System.IO.Path]::GetFullPath($PdfPath)
$powerPoint = $null
$deck = $null
$ownedEmptyInstance = $false
try {
    $powerPoint = New-Object -ComObject PowerPoint.Application
    $ownedEmptyInstance = ($powerPoint.Presentations.Count -eq 0)
    # Read-only and without a presentation window. Do not edit/save the PPTX.
    $deck = $powerPoint.Presentations.Open($deckPath, -1, 0, 0)
    $slideCount = $deck.Slides.Count
    # SaveAs with ppSaveAsPDF avoids optional-argument binding differences in
    # older PowerPoint COM interfaces. The read-only PPTX is not overwritten.
    $deck.SaveAs($destination, 32)
    Write-Output "Native PowerPoint PDF exported: $destination ($slideCount slides)"
} finally {
    if ($null -ne $deck) {
        $deck.Close()
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($deck)
    }
    if ($null -ne $powerPoint) {
        if ($ownedEmptyInstance -and $powerPoint.Presentations.Count -eq 0) {
            $powerPoint.Quit()
        }
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($powerPoint)
    }
}
