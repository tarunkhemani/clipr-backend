# Keep a weekly copy of the newest backup outside AWS, on the owner's PC. It stays encrypted.
#   powershell -File fetch-backup.ps1 -Bucket <name> -Folder D:\Freeclip-backups
# Uses the existing AWS profile "clipr". Keeps the newest 12 files that this script fetched.
param([Parameter(Mandatory)][string]$Bucket, [Parameter(Mandatory)][string]$Folder, [string]$AwsProfile = "clipr")
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force $Folder | Out-Null
$listed = aws s3api list-objects-v2 --bucket $Bucket --prefix nightly/ --profile $AwsProfile --region ap-south-1 --output json
if ($LASTEXITCODE) { throw "The list of backups could not be read." }
$newest = ($listed | Out-String | ConvertFrom-Json).Contents | Sort-Object LastModified | Select-Object -Last 1
if (-not $newest) { throw "There is no backup in $Bucket." }
if ([datetime]$newest.LastModified -lt (Get-Date).AddDays(-2)) { Write-Warning "The newest backup is older than two days." }
$target = Join-Path $Folder (Split-Path $newest.Key -Leaf)
if (-not (Test-Path $target)) {
    aws s3 cp "s3://$Bucket/$($newest.Key)" "$target.part" --profile $AwsProfile --region ap-south-1 --only-show-errors
    if ($LASTEXITCODE -or (Get-Item "$target.part").Length -ne $newest.Size) { throw "The backup did not arrive completely." }
    Move-Item "$target.part" $target
}
Get-ChildItem $Folder -Filter "freeclip-*.tar.gz.cms" | Sort-Object Name -Descending | Select-Object -Skip 12 | Remove-Item
Write-Output "Newest backup: $target"
