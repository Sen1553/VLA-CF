Add-Type -AssemblyName System.Drawing
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture
function Get-LabelPath($font,$style,$label) {
 $fontface=[System.Drawing.FontFamily]::new($font)
 $graph=[System.Drawing.Drawing2D.GraphicsPath]::new()
 $graph.AddString($label,$fontface,[int]$style,[single]160.0,[System.Drawing.PointF]::Empty,[System.Drawing.StringFormat]::GenericTypographic)
 $bb=$graph.GetBounds()
 $xx=$graph.PathPoints
 $tt=$graph.PathTypes
 $out=[System.Text.StringBuilder]::new()
 for ($i=0;$i -lt $xx.Length; $i++){
    $type=$tt[$i] -band 7
    $verb=switch ($type){ 0{'M'} 1{'L'} 3{'C'} }
    [void]$out.Append($verb)
    $length=if($type -eq 3){3}else{1}
    for ($j=0;$j -lt $length;$j++){
     if ($j) { $i++; [void]$out.Append(' ') }
     [void]$out.Append(('{0:0.##} {1:0.##}' -f ($xx[$i].X-$bb.Left),($xx[$i].Y-$bb.Top)))
    }
    if($tt[$i] -band 128){[void]$out.Append('Z')}
 }
 $graph.Dispose()
 $fontface.Dispose()
 return @{ w=$bb.Width; h=$bb.Height; d=$out.ToString() }
}
$labels=@{
 taste=Get-LabelPath 'Monotype Corsiva' 2 'Fresh Taste'
 wt=Get-LabelPath 'Arial Narrow' 1 'NET WT'
 amount=Get-LabelPath 'Arial Narrow' 1 '8 OZ'
 grams=Get-LabelPath 'Arial Narrow' 1 '(226 g)'
 unsalt=Get-LabelPath 'Century Gothic' 0 'UNSALTED'
 sticks=Get-LabelPath 'Century Gothic' 0 '2 Sticks'
}
$labels | ConvertTo-Json -Compress | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'labels.json') -Encoding utf8NoBOM
$labels.GetEnumerator() | ForEach-Object { [PSCustomObject]@{name=$_.Key;w=$_.Value.w;h=$_.Value.h;len=$_.Value.d.Length} }

