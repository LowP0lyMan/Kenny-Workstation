' Silent background launcher for Kenny Workstation (zero console window)
Option Explicit

Dim fso, shell, scriptDir, runPy, venvPyw, cmd, extraArgs, i

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
runPy = fso.BuildPath(scriptDir, "run.py")
venvPyw = fso.BuildPath(scriptDir, ".venv\Scripts\pythonw.exe")

extraArgs = ""
For i = 0 To WScript.Arguments.Count - 1
    extraArgs = extraArgs & " " & QuoteArg(WScript.Arguments(i))
Next

shell.CurrentDirectory = scriptDir
shell.Environment("PROCESS")("PYTHONUTF8") = "1"

If fso.FileExists(venvPyw) Then
    cmd = QuoteArg(venvPyw) & " " & QuoteArg(runPy) & extraArgs
ElseIf HasCommand(shell, "pyw") Then
    cmd = "pyw -3 " & QuoteArg(runPy) & extraArgs
ElseIf HasCommand(shell, "pythonw") Then
    cmd = "pythonw " & QuoteArg(runPy) & extraArgs
ElseIf HasCommand(shell, "py") Then
    cmd = "py -3 " & QuoteArg(runPy) & extraArgs
ElseIf HasCommand(shell, "python") Then
    cmd = "python " & QuoteArg(runPy) & extraArgs
Else
    MsgBox "Python 3 interpreter not found. Please install Python 3.11+ (with Add Python to PATH).", vbCritical, "Kenny Workstation"
    WScript.Quit 1
End If

' 0 = completely hidden window, False = do not wait
shell.Run cmd, 0, False

Function QuoteArg(val)
    QuoteArg = """" & Replace(CStr(val), """", """""") & """"
End Function

Function HasCommand(sh, name)
    Dim rc
    On Error Resume Next
    rc = sh.Run("cmd /c where " & name & " >nul 2>nul", 0, True)
    If Err.Number <> 0 Then
        HasCommand = False
        Err.Clear
    Else
        HasCommand = (rc = 0)
    End If
    On Error GoTo 0
End Function
