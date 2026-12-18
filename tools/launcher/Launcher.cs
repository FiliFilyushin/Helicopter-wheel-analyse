// Графический лаунчер для scripts/detect_wheels.py (Windows Forms, .NET Framework 4.x).
// Собирается встроенным компилятором C#: scripts/build_launcher.py -> dist/detect_wheels.exe
//
// Что делает:
//   - показывает список видео из data\raw_videos (можно добавить свой файл);
//   - при выборе видео показывает его параметры и примерное время обработки;
//   - запускает detect_wheels.py и показывает ход обработки (%, ETA, лог);
//   - кнопка «Остановить» аккуратно прерывает обработку и сохраняет частичные результаты.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

namespace HeliWheels
{
    internal static class Program
    {
        [STAThread]
        private static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            string root = FindRoot();
            if (root == null)
            {
                MessageBox.Show(
                    "Не найдена папка проекта (scripts\\detect_wheels.py).\n" +
                    "Положите detect_wheels.exe в папку проекта (рядом с папкой scripts).",
                    "Запуск обработки колёс", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            Application.Run(new MainForm(root));
        }

        private static string FindRoot()
        {
            string dir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            for (int i = 0; i < 6 && !string.IsNullOrEmpty(dir); i++)
            {
                if (File.Exists(Path.Combine(Path.Combine(Path.Combine(dir, "scripts"), "detect_wheels.py"))))
                    return dir;
                DirectoryInfo parent = Directory.GetParent(dir);
                dir = parent == null ? null : parent.FullName;
            }
            return null;
        }
    }

    internal sealed class MainForm : Form
    {
        private static readonly string[] VideoExts = { ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv" };
        private static readonly Regex ProgressRe = new Regex(@"\[(\d+)%\]", RegexOptions.Compiled);
        private static readonly Regex EstimateRe = new Regex(@"Оценка\s*:\s*~([0-9.,]+)\s*мин\s*\(([^)]+)\)", RegexOptions.Compiled);

        private readonly string root;
        private readonly string rawDir;
        private readonly string pythonExe;
        private readonly string stopFlag;
        private readonly List<string> videoPaths = new List<string>();

        private ComboBox cmbVideos;
        private Button btnRefresh, btnAdd, btnStart, btnStop, btnOpen;
        private CheckBox chkTta;
        private Label lblEstimate, lblProgress, lblParams, lblPick;
        private ProgressBar prg;
        private TextBox txtLog;

        private Process proc;
        private int estimateSeq;
        private string outputDir;
        private bool running;

        public MainForm(string root)
        {
            this.root = root;
            rawDir = Path.Combine(Path.Combine(root, "data"), "raw_videos");
            pythonExe = Path.Combine(Path.Combine(Path.Combine(root, ".venv"), "Scripts"), "python.exe");
            stopFlag = Path.Combine(Path.GetTempPath(), "heli_wheels_stop.flag");

            Text = "Обработка видео посадки вертолёта — поиск колёс";
            ClientSize = new Size(940, 660);
            MinimumSize = new Size(760, 520);
            StartPosition = FormStartPosition.CenterScreen;
            Font = new Font("Segoe UI", 9.5f);
            AutoScaleMode = AutoScaleMode.Font;

            lblPick = new Label();
            lblPick.Text = "Видео из папки data\\raw_videos:";
            lblPick.Location = new Point(14, 14);
            lblPick.AutoSize = true;
            Controls.Add(lblPick);

            cmbVideos = new ComboBox();
            cmbVideos.DropDownStyle = ComboBoxStyle.DropDownList;
            cmbVideos.Location = new Point(14, 40);
            cmbVideos.Size = new Size(680, 26);
            cmbVideos.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            cmbVideos.SelectedIndexChanged += delegate { UpdateEstimate(); };
            Controls.Add(cmbVideos);

            btnRefresh = new Button();
            btnRefresh.Text = "Обновить";
            btnRefresh.Location = new Point(704, 38);
            btnRefresh.Size = new Size(104, 28);
            btnRefresh.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnRefresh.Click += delegate { LoadVideos(null); };
            Controls.Add(btnRefresh);

            btnAdd = new Button();
            btnAdd.Text = "Добавить видео…";
            btnAdd.Location = new Point(814, 38);
            btnAdd.Size = new Size(112, 28);
            btnAdd.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnAdd.Click += delegate { AddVideo(); };
            Controls.Add(btnAdd);

            lblParams = new Label();
            lblParams.Text = "";
            lblParams.Location = new Point(14, 76);
            lblParams.Size = new Size(912, 20);
            lblParams.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            lblParams.ForeColor = Color.DimGray;
            Controls.Add(lblParams);

            lblEstimate = new Label();
            lblEstimate.Text = "Примерное время выполнения: —";
            lblEstimate.Location = new Point(14, 98);
            lblEstimate.Size = new Size(912, 20);
            lblEstimate.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            lblEstimate.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            Controls.Add(lblEstimate);

            chkTta = new CheckBox();
            chkTta.Text = "TTA: точнее на мелких колёсах, но примерно вдвое медленнее (снять — быстрее)";
            chkTta.Checked = true;
            chkTta.Location = new Point(14, 124);
            chkTta.Size = new Size(912, 24);
            chkTta.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(chkTta);

            btnStart = new Button();
            btnStart.Text = "▶  Запустить обработку";
            btnStart.Location = new Point(14, 158);
            btnStart.Size = new Size(220, 36);
            btnStart.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            btnStart.Click += delegate { StartRun(); };
            Controls.Add(btnStart);

            btnStop = new Button();
            btnStop.Text = "■  Остановить (сохранить частично)";
            btnStop.Location = new Point(244, 158);
            btnStop.Size = new Size(260, 36);
            btnStop.Enabled = false;
            btnStop.Click += delegate { StopRun(); };
            Controls.Add(btnStop);

            btnOpen = new Button();
            btnOpen.Text = "Открыть папку результатов";
            btnOpen.Location = new Point(660, 158);
            btnOpen.Size = new Size(260, 36);
            btnOpen.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            btnOpen.Enabled = false;
            btnOpen.Click += delegate { OpenResults(); };
            Controls.Add(btnOpen);

            prg = new ProgressBar();
            prg.Location = new Point(14, 204);
            prg.Size = new Size(912, 20);
            prg.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            prg.Minimum = 0;
            prg.Maximum = 100;
            Controls.Add(prg);

            lblProgress = new Label();
            lblProgress.Text = "Готов к запуску. Выберите видео и нажмите «Запустить обработку».";
            lblProgress.Location = new Point(14, 228);
            lblProgress.Size = new Size(912, 20);
            lblProgress.Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(lblProgress);

            txtLog = new TextBox();
            txtLog.Multiline = true;
            txtLog.ReadOnly = true;
            txtLog.ScrollBars = ScrollBars.Both;
            txtLog.WordWrap = false;
            txtLog.Font = new Font("Consolas", 9.5f);
            txtLog.Location = new Point(14, 256);
            txtLog.Size = new Size(912, 390);
            txtLog.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
            Controls.Add(txtLog);

            Load += delegate { LoadVideos(null); };
            FormClosing += delegate(object s, FormClosingEventArgs e)
            {
                if (running && proc != null && !proc.HasExited)
                {
                    if (MessageBox.Show("Обработка ещё идёт. Прервать её и сохранить частичные результаты?",
                            "Обработка колёс", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
                    {
                        e.Cancel = true;
                        return;
                    }
                    try { File.WriteAllText(stopFlag, "stop"); } catch { }
                    try { proc.WaitForExit(15000); } catch { }
                }
            };
        }

        // ---------- список видео ----------
        private void LoadVideos(string selectPath)
        {
            videoPaths.Clear();
            cmbVideos.Items.Clear();
            if (Directory.Exists(rawDir))
            {
                List<string> files = new List<string>();
                foreach (string f in Directory.GetFiles(rawDir))
                {
                    string ext = Path.GetExtension(f).ToLowerInvariant();
                    if (Array.IndexOf(VideoExts, ext) >= 0) files.Add(f);
                }
                files.Sort(delegate(string a, string b) { return string.Compare(a, b, StringComparison.OrdinalIgnoreCase); });
                foreach (string f in files)
                {
                    videoPaths.Add(f);
                    cmbVideos.Items.Add(Path.GetFileName(f));
                }
            }
            if (videoPaths.Count == 0)
            {
                lblParams.Text = "В папке data\\raw_videos нет видео — нажмите «Добавить видео…».";
                lblEstimate.Text = "Примерное время выполнения: —";
                UpdateButtons();
                return;
            }
            int idx = 0;
            if (selectPath != null)
            {
                int found = videoPaths.FindIndex(delegate(string p) { return string.Equals(p, selectPath, StringComparison.OrdinalIgnoreCase); });
                if (found >= 0) idx = found;
            }
            cmbVideos.SelectedIndex = idx;
            UpdateEstimate();
        }

        private void AddVideo()
        {
            if (running) return;
            using (OpenFileDialog dlg = new OpenFileDialog())
            {
                dlg.Title = "Выберите видео для добавления в data\\raw_videos";
                dlg.Filter = "Видео|*.mp4;*.avi;*.mov;*.mkv;*.webm;*.m4v;*.wmv|Все файлы|*.*";
                if (dlg.ShowDialog(this) != DialogResult.OK) return;
                string src = dlg.FileName;
                string dst = Path.Combine(rawDir, Path.GetFileName(src));
                try
                {
                    if (!Directory.Exists(rawDir)) Directory.CreateDirectory(rawDir);
                    if (!string.Equals(Path.GetFullPath(src), Path.GetFullPath(dst), StringComparison.OrdinalIgnoreCase))
                    {
                        if (File.Exists(dst))
                        {
                            if (MessageBox.Show("Файл с таким именем уже есть в data\\raw_videos. Заменить?",
                                    "Добавить видео", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
                            File.Copy(src, dst, true);
                        }
                        else
                        {
                            File.Copy(src, dst);
                        }
                    }
                    LoadVideos(dst);
                }
                catch (Exception ex)
                {
                    MessageBox.Show("Не удалось добавить видео: " + ex.Message, "Добавить видео",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
            }
        }

        // ---------- оценка времени ----------
        private void UpdateEstimate()
        {
            int idx = cmbVideos.SelectedIndex;
            if (idx < 0 || idx >= videoPaths.Count)
            {
                lblEstimate.Text = "Примерное время выполнения: —";
                lblParams.Text = "";
                return;
            }
            string path = videoPaths[idx];
            int my = ++estimateSeq;
            lblEstimate.Text = "Примерное время выполнения: считаю…";
            lblParams.Text = "";
            ThreadPool.QueueUserWorkItem(delegate
            {
                string header = RunEstimate(path);
                try
                {
                    if (!IsDisposed) BeginInvoke(new Action(delegate { ApplyEstimate(my, header); }));
                }
                catch { }
            });
        }

        private ProcessStartInfo MakePythonInfo(string arguments)
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pythonExe;
            psi.Arguments = arguments;
            psi.WorkingDirectory = root;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.RedirectStandardOutput = true;
            psi.RedirectStandardError = true;
            psi.StandardOutputEncoding = Encoding.UTF8;
            psi.StandardErrorEncoding = Encoding.UTF8;
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            return psi;
        }

        private string RunEstimate(string videoPath)
        {
            try
            {
                ProcessStartInfo psi = MakePythonInfo("scripts\\detect_wheels.py --source \"" + videoPath + "\" --estimate-only");
                using (Process p = Process.Start(psi))
                {
                    string text = p.StandardOutput.ReadToEnd();
                    p.StandardError.ReadToEnd();
                    if (!p.WaitForExit(60000)) { try { p.Kill(); } catch { } }
                    return text;
                }
            }
            catch (Exception ex)
            {
                return "ОШИБКА: " + ex.Message;
            }
        }

        private void ApplyEstimate(int seq, string header)
        {
            if (seq != estimateSeq) return;
            if (header == null || header.StartsWith("ОШИБКА"))
            {
                lblEstimate.Text = "Примерное время выполнения: не удалось оценить";
                lblParams.Text = "Проверьте, что .venv\\Scripts\\python.exe на месте.";
                return;
            }
            Match m = EstimateRe.Match(header);
            if (m.Success)
                lblEstimate.Text = "Примерное время выполнения: ~" + m.Groups[1].Value + " мин (" + m.Groups[2].Value + ")";
            else
                lblEstimate.Text = "Примерное время выполнения: —";
            string par = null;
            foreach (string raw in header.Split('\n'))
            {
                string line = raw.Trim();
                if (line.StartsWith("Параметры:"))
                {
                    par = line.Substring("Параметры:".Length).Trim();
                    break;
                }
            }
            lblParams.Text = par == null ? "" : ("Параметры видео: " + par);
            if (!running) ShowLog(header.Replace("\r\n", "\n") + "\n");
        }

        // ---------- запуск / остановка ----------
        private void ShowLog(string text)
        {
            txtLog.Clear();
            txtLog.Text = text.Replace("\r\n", "\n").Replace("\n", "\r\n");
            txtLog.SelectionStart = txtLog.Text.Length;
            txtLog.ScrollToCaret();
        }

        private void AppendLog(string line)
        {
            if (txtLog.TextLength > 400000)
            {
                txtLog.Text = txtLog.Text.Substring(txtLog.TextLength - 200000);
            }
            txtLog.AppendText(line + "\r\n");
        }

        private void StartRun()
        {
            if (running) return;
            int idx = cmbVideos.SelectedIndex;
            if (idx < 0 || idx >= videoPaths.Count)
            {
                MessageBox.Show("Сначала выберите видео в списке.", "Обработка колёс",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (!File.Exists(pythonExe))
            {
                MessageBox.Show("Не найден " + pythonExe + "\nПроверьте окружение (.venv).", "Обработка колёс",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            string video = videoPaths[idx];
            string stem = Path.GetFileNameWithoutExtension(video);
            outputDir = Path.Combine(Path.Combine(root, "outputs"), stem);
            try { if (File.Exists(stopFlag)) File.Delete(stopFlag); } catch { }

            StringBuilder args = new StringBuilder();
            args.Append("scripts\\detect_wheels.py --source \"").Append(video).Append("\"");
            args.Append(" --stop-file \"").Append(stopFlag).Append("\"");
            if (!chkTta.Checked) args.Append(" --no-augment");

            txtLog.Clear();
            prg.Value = 0;
            lblProgress.Text = "Запуск…";
            try
            {
                Process p = new Process();
                p.StartInfo = MakePythonInfo(args.ToString());
                p.EnableRaisingEvents = true;
                p.OutputDataReceived += delegate(object s, DataReceivedEventArgs e) { OnLine(e.Data); };
                p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                {
                    if (e.Data != null) OnLine("[stderr] " + e.Data);
                };
                p.Exited += delegate { OnProcExited(); };
                proc = p;
                SetRunning(true);
                p.Start();
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
            }
            catch (Exception ex)
            {
                SetRunning(false);
                lblProgress.Text = "Не удалось запустить обработку.";
                MessageBox.Show("Не удалось запустить: " + ex.Message, "Обработка колёс",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        private void StopRun()
        {
            if (!running || proc == null) return;
            try { File.WriteAllText(stopFlag, "stop"); } catch { }
            btnStop.Enabled = false;
            lblProgress.Text = "Останавливаю: сохраняю частичные результаты (CSV, meta, частичное видео)…";
        }

        private void OnLine(string line)
        {
            if (line == null) return;
            try
            {
                if (!IsDisposed) BeginInvoke(new Action<string>(HandleLine), line);
            }
            catch { }
        }

        private void HandleLine(string line)
        {
            AppendLog(line);
            Match m = ProgressRe.Match(line);
            if (m.Success)
            {
                int v = 0;
                int.TryParse(m.Groups[1].Value, out v);
                if (v < 0) v = 0;
                if (v > 100) v = 100;
                if (v >= prg.Value) prg.Value = v;
                lblProgress.Text = line.Trim();
            }
            else
            {
                string t = line.Trim();
                if (t.StartsWith("Этап ") || t.StartsWith("Старт") || t.StartsWith("[!]"))
                    lblProgress.Text = t;
            }
        }

        private void OnProcExited()
        {
            try
            {
                if (!IsDisposed) BeginInvoke(new Action(FinishRun));
            }
            catch { }
        }

        private void FinishRun()
        {
            int code = -1;
            try
            {
                if (proc != null)
                {
                    proc.WaitForExit();
                    code = proc.ExitCode;
                }
            }
            catch { }
            proc = null;
            SetRunning(false);
            string stem = cmbVideos.SelectedItem == null ? "" : Path.GetFileNameWithoutExtension(cmbVideos.SelectedItem.ToString());
            if (code == 0)
            {
                prg.Value = 100;
                lblProgress.Text = "Готово. Результаты в outputs\\" + stem + " (видео, CSV, meta).";
            }
            else if (code == 130)
            {
                lblProgress.Text = "Обработка прервана. Частичные результаты сохранены в outputs\\" + stem + ".";
            }
            else
            {
                lblProgress.Text = "Обработка завершилась с ошибкой (код " + code + ") — смотрите лог ниже.";
            }
            btnOpen.Enabled = outputDir != null && Directory.Exists(outputDir);
        }

        private void SetRunning(bool value)
        {
            running = value;
            cmbVideos.Enabled = !value;
            btnRefresh.Enabled = !value;
            btnAdd.Enabled = !value;
            chkTta.Enabled = !value;
            btnStart.Enabled = !value;
            btnStop.Enabled = value;
            if (value) btnOpen.Enabled = false;
        }

        private void UpdateButtons()
        {
            bool has = videoPaths.Count > 0;
            btnStart.Enabled = has && !running;
            btnOpen.Enabled = outputDir != null && Directory.Exists(outputDir) && !running;
        }

        private void OpenResults()
        {
            if (outputDir != null && Directory.Exists(outputDir))
            {
                try { Process.Start("explorer.exe", "\"" + outputDir + "\""); }
                catch { }
            }
        }
    }
}
