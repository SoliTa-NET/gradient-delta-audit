param(
    [Parameter(Mandatory = $true)]
    [string]$Python,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ToolArguments
)

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}
$projectRoot = Split-Path -Parent $PSScriptRoot
$launcher = 'import runpy,sys; sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module("grad_delta",run_name="__main__")'
& $Python -c $launcher $projectRoot @ToolArguments
exit $LASTEXITCODE
