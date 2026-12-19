#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace VrcHybridNtc.Editor
{
    /// <summary>
    /// One-click Unity 2022.3 Editor importer for V3 Per-Tile Bilinear BC5 NTC bundles
    /// exported by vrc_bc5_ntc.py (both single-bank and multi-bank).
    ///
    /// Copies raw DX11 BC5_UNORM, BC7_UNORM_SRGB, and DXT1 blocks verbatim from DDS files
    /// (zero PNG recompression), uses GraphicsFormatUtility with exact mipCount so 2-mip
    /// BC5 latent arrays serialize at exact 1.25x VRAM (never 12-mip bloat), enforces
    /// TextureWrapMode.Clamp on BasisArray (zero tile-wrap seam bleed), preserves existing
    /// asset GUIDs and material tweaks on reimport, and wires a ready-to-use Material.
    /// </summary>
    public static class ImportV3BC5NTC
    {
        private const uint FOURCC_DXT1 = 0x31545844; // "DXT1"
        private const uint FOURCC_DX10 = 0x30315844; // "DX10"
        private const uint DXGI_BC5_UNORM = 83;
        private const uint DXGI_BC7_UNORM_SRGB = 99;

        [MenuItem("Tools/VRC Hybrid NTC/Import V3 BC5 Bundle Folder...")]
        public static void ImportV3BundleMenu()
        {
            string bundleDir = EditorUtility.OpenFolderPanel("Select vrc_bc5_ntc (V3) bundle folder", "", "");
            if (string.IsNullOrEmpty(bundleDir)) return;

            string folderName = Path.GetFileName(bundleDir.TrimEnd('/', '\\'));
            string targetAssetDir = "Assets/VRC_BC5NTC_" + folderName;
            ImportBundle(bundleDir, targetAssetDir);
        }

        public static void ImportBundle(string bundleDir, string targetAssetDir)
        {
            if (File.Exists(Path.Combine(bundleDir, "v3_multibank_manifest.json")))
            {
                ImportMultiBankBundle(bundleDir, targetAssetDir);
                return;
            }
            if (File.Exists(Path.Combine(bundleDir, "v3_manifest.json")))
            {
                ImportSingleBankBundle(bundleDir, targetAssetDir);
                return;
            }
            throw new FileNotFoundException(
                "Missing v3_manifest.json or v3_multibank_manifest.json in " + bundleDir);
        }

        public struct DdsInfo
        {
            public int size;
            public int mipCount;
            public uint dxgiFormat;
            public byte[] body;
        }

        public static DdsInfo ReadDds(string path)
        {
            byte[] data = File.ReadAllBytes(path);
            if (data.Length < 128 || BitConverter.ToUInt32(data, 0) != 0x20534444)
                throw new Exception($"Invalid DDS magic: {path}");
            int h = (int)BitConverter.ToUInt32(data, 12);
            int w = (int)BitConverter.ToUInt32(data, 16);
            int mips = Math.Max(1, (int)BitConverter.ToUInt32(data, 28));
            uint fourCC = BitConverter.ToUInt32(data, 84);
            if (h != w) throw new Exception($"Expected square DDS at {path}, got {w}x{h}");

            int headerBytes = 128;
            uint dxgi = 0;
            if (fourCC == FOURCC_DX10)
            {
                if (data.Length < 148) throw new Exception($"Truncated DX10 DDS: {path}");
                dxgi = BitConverter.ToUInt32(data, 128);
                headerBytes = 148;
            }
            else if (fourCC == FOURCC_DXT1)
            {
                dxgi = 71; // BC1
            }
            else
            {
                throw new Exception($"Unsupported DDS FourCC 0x{fourCC:X8} at {path}");
            }

            byte[] body = new byte[data.Length - headerBytes];
            Buffer.BlockCopy(data, headerBytes, body, 0, body.Length);
            return new DdsInfo { size = w, mipCount = mips, dxgiFormat = dxgi, body = body };
        }

        public static Texture2DArray CreateBcTexture2DArray(
            string[] ddsPaths,
            TextureFormat texFormat,
            bool linear,
            TextureWrapMode wrap,
            int anisoLevel,
            string assetPath)
        {
            if (ddsPaths == null || ddsPaths.Length == 0)
                throw new ArgumentException("Empty DDS list");
            DdsInfo first = ReadDds(ddsPaths[0]);
            var gfxFmt = GraphicsFormatUtility.GetGraphicsFormat(texFormat, !linear);
            var flags = (first.mipCount > 1) ? TextureCreationFlags.MipChain : TextureCreationFlags.None;
            var arr = new Texture2DArray(first.size, first.size, ddsPaths.Length, gfxFmt, flags, first.mipCount);
            arr.wrapMode = wrap;
            arr.filterMode = FilterMode.Bilinear;
            arr.anisoLevel = anisoLevel;

            int bpb = (texFormat == TextureFormat.DXT1) ? 8 : 16;
            for (int slice = 0; slice < ddsPaths.Length; slice++)
            {
                DdsInfo info = (slice == 0) ? first : ReadDds(ddsPaths[slice]);
                if (info.size != first.size || info.mipCount != first.mipCount)
                    throw new Exception($"Mismatched DDS slice {ddsPaths[slice]}");
                int offset = 0;
                int s = info.size;
                for (int m = 0; m < info.mipCount; m++)
                {
                    int blks = Math.Max(1, (s + 3) / 4);
                    int len = blks * blks * bpb;
                    byte[] lvl = new byte[len];
                    Buffer.BlockCopy(info.body, offset, lvl, 0, len);
                    arr.SetPixelData(lvl, m, slice, 0);
                    offset += len;
                    s = Math.Max(1, s >> 1);
                }
            }
            arr.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            return SaveOrUpdateAsset(arr, assetPath);
        }

        public static Texture2D CreateBcTexture2D(
            string ddsPath,
            TextureFormat texFormat,
            bool linear,
            TextureWrapMode wrap,
            int anisoLevel,
            string assetPath)
        {
            DdsInfo info = ReadDds(ddsPath);
            var gfxFmt = GraphicsFormatUtility.GetGraphicsFormat(texFormat, !linear);
            var flags = (info.mipCount > 1) ? TextureCreationFlags.MipChain : TextureCreationFlags.None;
            var tex = new Texture2D(info.size, info.size, gfxFmt, info.mipCount, flags);
            tex.wrapMode = wrap;
            tex.filterMode = FilterMode.Bilinear;
            tex.anisoLevel = anisoLevel;
            tex.LoadRawTextureData(info.body);
            tex.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            return SaveOrUpdateAsset(tex, assetPath);
        }

        public static Texture2DArray CreateRawBasisArray(
            string rawPath,
            int grid,
            int slices,
            bool isRgbaHalf,
            string assetPath)
        {
            byte[] raw = File.ReadAllBytes(rawPath);
            int bpp = isRgbaHalf ? 8 : 4;
            int sliceBytes = grid * grid * bpp;
            if (raw.Length != slices * sliceBytes)
                throw new Exception($"Basis byte mismatch at {rawPath}: expected {slices * sliceBytes}, got {raw.Length}");

            TextureFormat fmt = isRgbaHalf ? TextureFormat.RGBAHalf : TextureFormat.RGBA32;
            var arr = new Texture2DArray(grid, grid, slices, fmt, mipChain: false, linear: true);
            arr.wrapMode = TextureWrapMode.Clamp; // Mandatory Clamp: zero wrap bleed on per-tile basis!
            arr.filterMode = FilterMode.Bilinear;
            arr.anisoLevel = 0;

            for (int s = 0; s < slices; s++)
            {
                byte[] sliceData = new byte[sliceBytes];
                Buffer.BlockCopy(raw, s * sliceBytes, sliceData, 0, sliceBytes);
                arr.SetPixelData(sliceData, 0, s, 0);
            }
            arr.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            return SaveOrUpdateAsset(arr, assetPath);
        }

        /// <summary>
        /// Imports a single-bank v3_manifest.json bundle into targetAssetDir.
        /// </summary>
        public static void ImportSingleBankBundle(string bundleDir, string targetAssetDir)
        {
            string manPath = Path.Combine(bundleDir, "v3_manifest.json");
            if (!File.Exists(manPath))
                throw new FileNotFoundException("Missing v3_manifest.json", manPath);
            string json = File.ReadAllText(manPath);

            EnsureFolder(targetAssetDir);
            string projectRoot = Directory.GetParent(Application.dataPath).FullName;
            string diskTarget = Path.Combine(projectRoot, targetAssetDir);

            // Copy HLSL decoder + shader
            string cgSrc = Path.Combine(bundleDir, "VRC_BC5NTC_Decoder.cginc");
            string shSrc = Path.Combine(bundleDir, "VRC_BC5NTC_Wardrobe.shader");
            if (File.Exists(cgSrc)) File.Copy(cgSrc, Path.Combine(diskTarget, "VRC_BC5NTC_Decoder.cginc"), true);
            if (File.Exists(shSrc)) File.Copy(shSrc, Path.Combine(diskTarget, "VRC_BC5NTC_Wardrobe.shader"), true);

            // 1. BC5_UNORM single-bank latent Texture2D files (Lat0..Lat{K-1}.dds)
            int nBc5 = ExtractInt(json, "\"channels\"") / 2;
            var latTextures = new Texture2D[nBc5];
            for (int k = 0; k < nBc5; k++)
            {
                string ddsPath = Path.Combine(bundleDir, $"Lat{k}.dds");
                latTextures[k] = CreateBcTexture2D(
                    ddsPath, TextureFormat.BC5, linear: true,
                    TextureWrapMode.Repeat, anisoLevel: 4,
                    assetPath: $"{targetAssetDir}/Lat{k}.asset");
            }

            // 2. CoarseArray (BC7_UNORM_SRGB)
            var coarseList = new List<string>();
            var coarseSection = Regex.Match(json, "\"coarse_slices\"\\s*:\\s*\\[(.*?)\\]", RegexOptions.Singleline);
            foreach (Match m in Regex.Matches(coarseSection.Groups[1].Value, "\"file\"\\s*:\\s*\"([^\"]+)\""))
                coarseList.Add(Path.Combine(bundleDir, "CoarseArray", m.Groups[1].Value));
            var coarseArr = CreateBcTexture2DArray(
                coarseList.ToArray(), TextureFormat.BC7, linear: false,
                TextureWrapMode.Repeat, anisoLevel: 4,
                assetPath: $"{targetAssetDir}/V3_CoarseArray.asset");

            // 3. BasisArray (RGBA32 or RGBAHalf, Linear, Clamp)
            int grid = ExtractInt(json, "\"grid\"");
            int slices = ExtractInt(json, "\"slices\"");
            bool isHalf = json.Contains("\"RGBAHalf\"");
            string basisFile = isHalf ? "BasisArray.rgba16f" : "BasisArray.rgba32";
            var basisArr = CreateRawBasisArray(
                Path.Combine(bundleDir, basisFile), grid, slices, isHalf,
                assetPath: $"{targetAssetDir}/V3_BasisArray.asset");

            // 4. Fallback_256 (DXT1 sRGB)
            var fallbackTex = CreateBcTexture2D(
                Path.Combine(bundleDir, "Fallback_256.dds"), TextureFormat.DXT1, linear: false,
                TextureWrapMode.Repeat, anisoLevel: 2,
                assetPath: $"{targetAssetDir}/V3_Fallback_256.asset");

            AssetDatabase.Refresh();
            if (File.Exists(Path.Combine(diskTarget, "VRC_BC5NTC_Decoder.cginc")))
                AssetDatabase.ImportAsset($"{targetAssetDir}/VRC_BC5NTC_Decoder.cginc", ImportAssetOptions.ForceUpdate);
            if (File.Exists(Path.Combine(diskTarget, "VRC_BC5NTC_Wardrobe.shader")))
                AssetDatabase.ImportAsset($"{targetAssetDir}/VRC_BC5NTC_Wardrobe.shader", ImportAssetOptions.ForceUpdate);

            // 5. Create or update ready-to-use Material
            string matPath = $"{targetAssetDir}/V3_Wardrobe.mat";
            var shader = AssetDatabase.LoadAssetAtPath<Shader>($"{targetAssetDir}/VRC_BC5NTC_Wardrobe.shader")
                         ?? Shader.Find("VRChat/BC5NTC/WardrobeV3");
            if (shader != null)
            {
                var mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
                if (mat == null)
                {
                    mat = new Material(shader);
                    AssetDatabase.CreateAsset(mat, matPath);
                }
                else
                {
                    mat.shader = shader;
                }
                mat.SetTexture("_MainTex", fallbackTex);
                for (int k = 0; k < nBc5; k++) mat.SetTexture($"_Lat{k}", latTextures[k]);
                mat.SetTexture("_BasisArray", basisArr);
                mat.SetTexture("_CoarseArray", coarseArr);
                EditorUtility.SetDirty(mat);
            }

            AssetDatabase.SaveAssets();
            Debug.Log($"[ImportV3BC5NTC] Imported single-bank V3 bundle into {targetAssetDir} ({nBc5} BC5 lats, {coarseList.Count} BC7 coarse slices, {slices} Clamp basis slices).");
        }

        /// <summary>
        /// Imports a multi-bank v3_multibank_manifest.json bundle into targetAssetDir.
        /// </summary>
        public static void ImportMultiBankBundle(string bundleDir, string targetAssetDir)
        {
            string manPath = Path.Combine(bundleDir, "v3_multibank_manifest.json");
            if (!File.Exists(manPath))
                throw new FileNotFoundException("Missing v3_multibank_manifest.json", manPath);
            string json = File.ReadAllText(manPath);

            EnsureFolder(targetAssetDir);
            string projectRoot = Directory.GetParent(Application.dataPath).FullName;
            string diskTarget = Path.Combine(projectRoot, targetAssetDir);

            // Copy HLSL header + standalone multi-bank shader
            string cgSrc = Path.Combine(bundleDir, "VRC_BC5NTC_MultiBank.cginc");
            string shSrc = Path.Combine(bundleDir, "VRC_BC5NTC_MultiBank.shader");
            if (File.Exists(cgSrc)) File.Copy(cgSrc, Path.Combine(diskTarget, "VRC_BC5NTC_MultiBank.cginc"), true);
            if (File.Exists(shSrc)) File.Copy(shSrc, Path.Combine(diskTarget, "VRC_BC5NTC_MultiBank.shader"), true);

            // 1. Lat arrays (BC5_UNORM, Linear, Repeat, exact mipCount)
            var latArrays = new List<Texture2DArray>();
            var latMatches = Regex.Matches(json, "\"name\"\\s*:\\s*\"(Lat\\d+)\".*?\"slices\"\\s*:\\s*\\[(.*?)\\]", RegexOptions.Singleline);
            foreach (Match m in latMatches)
            {
                string latName = m.Groups[1].Value;
                var files = new List<string>();
                foreach (Match fm in Regex.Matches(m.Groups[2].Value, "\"file\"\\s*:\\s*\"([^\"]+)\""))
                    files.Add(Path.Combine(bundleDir, fm.Groups[1].Value));
                var arr = CreateBcTexture2DArray(
                    files.ToArray(), TextureFormat.BC5, linear: true,
                    TextureWrapMode.Repeat, anisoLevel: 4,
                    assetPath: $"{targetAssetDir}/V3_{latName}.asset");
                latArrays.Add(arr);
            }

            // 2. CoarseArray (BC7_UNORM_SRGB, sRGB, Repeat)
            var coarseList = new List<string>();
            var coarseSection = Regex.Match(json, "\"coarse_slices\"\\s*:\\s*\\[(.*?)\\]", RegexOptions.Singleline);
            foreach (Match m in Regex.Matches(coarseSection.Groups[1].Value, "\"file\"\\s*:\\s*\"([^\"]+)\""))
                coarseList.Add(Path.Combine(bundleDir, m.Groups[1].Value));
            var coarseArr = CreateBcTexture2DArray(
                coarseList.ToArray(), TextureFormat.BC7, linear: false,
                TextureWrapMode.Repeat, anisoLevel: 4,
                assetPath: $"{targetAssetDir}/V3_CoarseArray.asset");

            // 3. BasisArray (RGBA32 or RGBAHalf, Linear, Clamp)
            int grid = ExtractInt(json, "\"grid\"");
            int slices = ExtractInt(json, "\"slices\"");
            bool isHalf = json.Contains("\"RGBAHalf\"");
            string basisFile = isHalf ? "BasisArray.rgba16f" : "BasisArray.rgba32";
            var basisArr = CreateRawBasisArray(
                Path.Combine(bundleDir, basisFile), grid, slices, isHalf,
                assetPath: $"{targetAssetDir}/V3_BasisArray.asset");

            // 4. Fallback_256 (DXT1 sRGB)
            var fallbackTex = CreateBcTexture2D(
                Path.Combine(bundleDir, "Fallback_256.dds"), TextureFormat.DXT1, linear: false,
                TextureWrapMode.Repeat, anisoLevel: 2,
                assetPath: $"{targetAssetDir}/V3_Fallback_256.asset");

            AssetDatabase.Refresh();
            if (File.Exists(Path.Combine(diskTarget, "VRC_BC5NTC_MultiBank.cginc")))
                AssetDatabase.ImportAsset($"{targetAssetDir}/VRC_BC5NTC_MultiBank.cginc", ImportAssetOptions.ForceUpdate);
            if (File.Exists(Path.Combine(diskTarget, "VRC_BC5NTC_MultiBank.shader")))
                AssetDatabase.ImportAsset($"{targetAssetDir}/VRC_BC5NTC_MultiBank.shader", ImportAssetOptions.ForceUpdate);

            // 5. Create or update ready-to-use Material
            string matPath = $"{targetAssetDir}/V3_MultiBank.mat";
            var shader = AssetDatabase.LoadAssetAtPath<Shader>($"{targetAssetDir}/VRC_BC5NTC_MultiBank.shader")
                         ?? Shader.Find("VRChat/BC5NTC/MultiBankV3");
            if (shader != null)
            {
                var mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
                if (mat == null)
                {
                    mat = new Material(shader);
                    AssetDatabase.CreateAsset(mat, matPath);
                }
                else
                {
                    mat.shader = shader;
                }
                mat.SetTexture("_MainTex", fallbackTex);
                for (int k = 0; k < latArrays.Count; k++) mat.SetTexture($"_V3Lat{k}", latArrays[k]);
                mat.SetTexture("_V3Basis", basisArr);
                mat.SetTexture("_V3Coarse", coarseArr);
                EditorUtility.SetDirty(mat);
            }

            AssetDatabase.SaveAssets();
            Debug.Log($"[ImportV3BC5NTC] Imported multi-bank V3 bundle into {targetAssetDir} ({latArrays.Count} BC5 Lat arrays, {coarseList.Count} BC7 coarse slices, {slices} Clamp basis slices).");
        }

        private static T SaveOrUpdateAsset<T>(T newObj, string assetPath) where T : UnityEngine.Object
        {
            string dir = Path.GetDirectoryName(assetPath);
            if (!string.IsNullOrEmpty(dir)) EnsureFolder(dir.Replace('\\', '/'));

            var existing = AssetDatabase.LoadAssetAtPath<T>(assetPath);
            if (existing != null)
            {
                // Preserve existing GUID on reimport!
                EditorUtility.CopySerialized(newObj, existing);
                EditorUtility.SetDirty(existing);
                UnityEngine.Object.DestroyImmediate(newObj);
                return existing;
            }
            AssetDatabase.CreateAsset(newObj, assetPath);
            return AssetDatabase.LoadAssetAtPath<T>(assetPath);
        }

        private static void EnsureFolder(string assetDir)
        {
            string[] parts = assetDir.Split('/');
            string cur = parts[0];
            for (int i = 1; i < parts.Length; i++)
            {
                string next = cur + "/" + parts[i];
                if (!AssetDatabase.IsValidFolder(next))
                    AssetDatabase.CreateFolder(cur, parts[i]);
                cur = next;
            }
        }

        private static int ExtractInt(string json, string key)
        {
            var m = Regex.Match(json, Regex.Escape(key) + "\\s*:\\s*(\\d+)");
            if (!m.Success) throw new Exception($"Missing int key {key}");
            return int.Parse(m.Groups[1].Value);
        }
    }
}
#endif
