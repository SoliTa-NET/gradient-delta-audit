param(
    [Parameter(Mandatory = $true)]
    [string]$Python
)

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Python executable not found: $Python"
}
$projectRoot = Split-Path -Parent $PSScriptRoot
$launcher = 'import pathlib,sys,unittest; sys.dont_write_bytecode=True; root=pathlib.Path(sys.argv[1]); sys.path.insert(0,str(root)); suite=unittest.defaultTestLoader.discover(str(root / "tests")); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(not result.wasSuccessful())'
& $Python -c $launcher $projectRoot
exit $LASTEXITCODE
