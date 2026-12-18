#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace VrcHybridNtc.Editor
{
    /// <summary>
    /// One-click Unity 2022.3 Editor importer for bundles exported by vrc_hybrid_ntc.py.
    ///
    /// Copies raw DX11 BC1 (DXT1) blocks verbatim from DDS files into native Unity Texture2D /
    /// Texture2DArray assets (zero PNG recompression loss), configures Linear vs sRGB flags,
    /// loads slices in exact manifest order, preserves existing asset GUIDs & material tweaks
    /// on reimport, and wires up a ready-to-use Material.
    /// </summary>
    public static class ImportHybridNTC
    {
        [MenuItem("Tools/VRC Hybrid NTC/Import Bundle Folder...")]
        public static void ImportBundleMenu()
        {
            string bundleDir = EditorUtility.OpenFolderPanel("Select vrc_hybrid_ntc bundle folder", "", "");
            if (string.IsNullOrEmpty(bundleDir)) return;

            string targetFolder = "Assets/VRC_HybridNTC_" + Path.GetFileName(bundleDir.TrimEnd('/', '\\'));
            ImportBundle(bundleDir, targetFolder);
        }

        [Serializable]
        private class SliceFileEntry { public string file; }

        [Serializable]
        private class SingleBankManifestLite
        {
            public string row_order;
            public SliceFileEntry[] coarse_slices;
        }

        [Serializable]
        private class LatentArrayEntry
        {
            public string name;
            public SliceFileEntry[] slices;
        }

        [Serializable]
        private class WeightLutInfo
        {
            public string file;
            public int width;
            public int height;
        }

        [Serializable]
        private class MultiBankManifestLite
        {
            public string weight_mode;
            public string row_order;
            public WeightLutInfo weight_lut;
            public LatentArrayEntry[] latent_arrays;
            public SliceFileEntry[] coarse_slices;
        }

        public static void ImportBundle(string sourceDir, string unityAssetDir)
        {
            if (File.Exists(Path.Combine(sourceDir, "multibank_manifest.json")))
            {
                ImportMultiBankBundle(sourceDir, unityAssetDir);
                return;
            }
            string manifestPath = Path.Combine(sourceDir, "bundle_manifest.json");
            if (!File.Exists(manifestPath))
                throw new FileNotFoundException("Missing bundle_manifest.json or multibank_manifest.json in " + sourceDir);
            var manifest = JsonUtility.FromJson<SingleBankManifestLite>(File.ReadAllText(manifestPath));

            EnsureFolder(unityAssetDir);
            string projectRoot = Directory.GetParent(Application.dataPath).FullName;
            string diskTarget = Path.Combine(projectRoot, unityAssetDir);

            File.Copy(
                Path.Combine(sourceDir, "VRC_HybridNTC_Decoder.cginc"),
                Path.Combine(diskTarget, "VRC_HybridNTC_Decoder.cginc"),
                overwrite: true);
            File.Copy(
                Path.Combine(sourceDir, "VRC_HybridNTC_Wardrobe.shader"),
                Path.Combine(diskTarget, "VRC_HybridNTC_Wardrobe.shader"),
                overwrite: true);

            // Create/update verbatim linear DXT1 Texture2D assets for Lat0..Lat3 (preserving GUIDs)
            var latTextures = new Texture2D[4];
            for (int i = 0; i < 4; i++)
            {
                string ddsPath = Path.Combine(sourceDir, $"Lat{i}.dds");
                var tex = CreateBc1Texture2DFromDds(ddsPath, isLinear: true, aniso: 2);
                latTextures[i] = SaveOrUpdateAsset(tex, $"{unityAssetDir}/Lat{i}.asset");
            }

            // Create/update verbatim sRGB DXT1 fallback Texture2D (256x256, ~43.7 KiB)
            var fallbackTex = SaveOrUpdateAsset(
                CreateBc1Texture2DFromDds(Path.Combine(sourceDir, "Fallback_256.dds"), isLinear: false, aniso: 2),
                $"{unityAssetDir}/Fallback_256.asset");

            // Create/update verbatim sRGB DXT1 Texture2DArray for CoarseArray in exact manifest order
            Texture2DArray coarseArray = null;
            string coarseDir = Path.Combine(sourceDir, "CoarseArray");
            string[] coarseSlices = null;
            if (manifest != null && manifest.coarse_slices != null && manifest.coarse_slices.Length > 0)
                coarseSlices = manifest.coarse_slices.Select(s => Path.Combine(coarseDir, s.file)).ToArray();
            else if (Directory.Exists(coarseDir))
                coarseSlices = Directory.GetFiles(coarseDir, "*.dds").OrderBy(p => p, StringComparer.Ordinal).ToArray();

            if (coarseSlices != null && coarseSlices.Length > 0)
            {
                coarseArray = SaveOrUpdateAsset(
                    CreateBc1Texture2DArrayFromDds(coarseSlices, isLinear: false, aniso: 4),
                    $"{unityAssetDir}/CoarseArray.asset");
            }

            AssetDatabase.ImportAsset($"{unityAssetDir}/VRC_HybridNTC_Decoder.cginc", ImportAssetOptions.ForceUpdate);
            AssetDatabase.ImportAsset($"{unityAssetDir}/VRC_HybridNTC_Wardrobe.shader", ImportAssetOptions.ForceUpdate);
            AssetDatabase.Refresh();

            Shader shader = AssetDatabase.LoadAssetAtPath<Shader>($"{unityAssetDir}/VRC_HybridNTC_Wardrobe.shader");
            if (shader == null)
                throw new InvalidOperationException("Failed to compile VRC_HybridNTC_Wardrobe.shader");

            string matPath = $"{unityAssetDir}/HybridNTC_Wardrobe.mat";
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
            for (int i = 0; i < 4; i++)
                mat.SetTexture($"_Lat{i}", latTextures[i]);
            if (coarseArray != null)
                mat.SetTexture("_CoarseArray", coarseArray);
            EditorUtility.SetDirty(mat);
            AssetDatabase.SaveAssets();

            if (manifest != null && manifest.row_order == "top_down")
                Debug.LogWarning("[VRC Hybrid NTC] Bundle has row_order=top_down. Standard Unity mesh UVs expect unity_bottom_up.");

            Debug.Log($"[VRC Hybrid NTC] Imported bundle into {unityAssetDir} (CoarseArray slices: {(coarseArray ? coarseArray.depth : 0)}, RowOrder: {manifest?.row_order}).");
        }

        public static void ImportMultiBankBundle(string sourceDir, string unityAssetDir)
        {
            string manifestPath = Path.Combine(sourceDir, "multibank_manifest.json");
            if (!File.Exists(manifestPath))
                throw new FileNotFoundException("Missing multibank_manifest.json in " + sourceDir);
            var manifest = JsonUtility.FromJson<MultiBankManifestLite>(File.ReadAllText(manifestPath));

            EnsureFolder(unityAssetDir);
            string projectRoot = Directory.GetParent(Application.dataPath).FullName;
            string diskTarget = Path.Combine(projectRoot, unityAssetDir);

            File.Copy(
                Path.Combine(sourceDir, "VRC_HybridNTC_MultiBank.cginc"),
                Path.Combine(diskTarget, "VRC_HybridNTC_MultiBank.cginc"),
                overwrite: true);
            File.Copy(
                Path.Combine(sourceDir, "VRC_HybridNTC_MultiBank.shader"),
                Path.Combine(diskTarget, "VRC_HybridNTC_MultiBank.shader"),
                overwrite: true);

            // Create/update verbatim linear DXT1 Texture2DArray assets for Lat0..Lat3 in manifest order
            var latArrays = new Texture2DArray[4];
            for (int i = 0; i < 4; i++)
            {
                string[] slices;
                if (manifest != null && manifest.latent_arrays != null && manifest.latent_arrays.Length > i
                    && manifest.latent_arrays[i].slices != null && manifest.latent_arrays[i].slices.Length > 0)
                {
                    slices = manifest.latent_arrays[i].slices.Select(s => Path.Combine(sourceDir, s.file)).ToArray();
                }
                else
                {
                    string latDir = Path.Combine(sourceDir, "LatArrays", $"Lat{i}");
                    slices = Directory.GetFiles(latDir, "*.dds").OrderBy(p => p, StringComparer.Ordinal).ToArray();
                }
                if (slices.Length == 0)
                    throw new FileNotFoundException($"No DDS slices found for Lat{i} in {sourceDir}");
                latArrays[i] = SaveOrUpdateAsset(
                    CreateBc1Texture2DArrayFromDds(slices, isLinear: true, aniso: 2),
                    $"{unityAssetDir}/Lat{i}.asset");
            }

            // Create/update verbatim sRGB DXT1 fallback Texture2D (256x256, ~43.7 KiB)
            var fallbackTex = SaveOrUpdateAsset(
                CreateBc1Texture2DFromDds(Path.Combine(sourceDir, "Fallback_256.dds"), isLinear: false, aniso: 2),
                $"{unityAssetDir}/Fallback_256.asset");

            // Create/update verbatim sRGB DXT1 Texture2DArray for CoarseArray in exact manifest order
            Texture2DArray coarseArray = null;
            string[] coarseSlices = null;
            if (manifest != null && manifest.coarse_slices != null && manifest.coarse_slices.Length > 0)
                coarseSlices = manifest.coarse_slices.Select(s => Path.Combine(sourceDir, s.file)).ToArray();
            else
            {
                string coarseDir = Path.Combine(sourceDir, "CoarseArray");
                if (Directory.Exists(coarseDir))
                    coarseSlices = Directory.GetFiles(coarseDir, "*.dds").OrderBy(p => p, StringComparer.Ordinal).ToArray();
            }
            if (coarseSlices != null && coarseSlices.Length > 0)
            {
                coarseArray = SaveOrUpdateAsset(
                    CreateBc1Texture2DArrayFromDds(coarseSlices, isLinear: false, aniso: 4),
                    $"{unityAssetDir}/CoarseArray.asset");
            }

            // Optional RGBA16F Weight LUT (verified bit-exact in D3D11 + Unity Win64 bundles)
            Texture2D weightLut = null;
            if (manifest != null && manifest.weight_mode == "lut" && manifest.weight_lut != null && !string.IsNullOrEmpty(manifest.weight_lut.file))
            {
                string lutPath = Path.Combine(sourceDir, manifest.weight_lut.file);
                byte[] lutBytes = File.ReadAllBytes(lutPath);
                var lutTex = new Texture2D(manifest.weight_lut.width, manifest.weight_lut.height, TextureFormat.RGBAHalf, mipChain: false, linear: true);
                lutTex.LoadRawTextureData(lutBytes);
                lutTex.Apply(updateMipmaps: false, makeNoLongerReadable: true);
                lutTex.filterMode = FilterMode.Point;
                lutTex.wrapMode = TextureWrapMode.Clamp;
                lutTex.anisoLevel = 0;
                weightLut = SaveOrUpdateAsset(lutTex, $"{unityAssetDir}/WeightLUT.asset");
            }

            AssetDatabase.ImportAsset($"{unityAssetDir}/VRC_HybridNTC_MultiBank.cginc", ImportAssetOptions.ForceUpdate);
            AssetDatabase.ImportAsset($"{unityAssetDir}/VRC_HybridNTC_MultiBank.shader", ImportAssetOptions.ForceUpdate);
            AssetDatabase.Refresh();

            Shader shader = AssetDatabase.LoadAssetAtPath<Shader>($"{unityAssetDir}/VRC_HybridNTC_MultiBank.shader");
            if (shader == null)
                throw new InvalidOperationException("Failed to compile VRC_HybridNTC_MultiBank.shader");

            string matPath = $"{unityAssetDir}/HybridNTC_MultiBank.mat";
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
            for (int i = 0; i < 4; i++)
                mat.SetTexture($"_Lat{i}", latArrays[i]);
            if (coarseArray != null)
                mat.SetTexture("_CoarseArray", coarseArray);
            if (weightLut != null)
                mat.SetTexture("_WeightLUT", weightLut);
            EditorUtility.SetDirty(mat);
            AssetDatabase.SaveAssets();

            if (manifest != null && manifest.row_order == "top_down")
                Debug.LogWarning("[VRC Hybrid NTC] Bundle has row_order=top_down. Standard Unity mesh UVs expect unity_bottom_up.");

            Debug.Log($"[VRC Hybrid NTC] Imported multi-bank bundle into {unityAssetDir} (Banks: {latArrays[0].depth}, Coarse slices: {(coarseArray ? coarseArray.depth : 0)}, WeightMode: {manifest?.weight_mode}, RowOrder: {manifest?.row_order}).");
        }

        private static (int size, int mipCount, byte[] rawBody) ReadDdsBc1(string path)
        {
            byte[] all = File.ReadAllBytes(path);
            if (all.Length < 128 || all[0] != 'D' || all[1] != 'D' || all[2] != 'S' || all[3] != ' ')
                throw new InvalidDataException("Invalid DDS header: " + path);
            int height = BitConverter.ToInt32(all, 12);
            int width = BitConverter.ToInt32(all, 16);
            int mips = Math.Max(1, BitConverter.ToInt32(all, 28));
            int fourCc = BitConverter.ToInt32(all, 84);
            if (fourCc != 0x31545844) // "DXT1"
                throw new InvalidDataException($"Expected DXT1 (BC1) DDS FourCC in {path}, got 0x{fourCc:X8}");
            if (width != height || width <= 0)
                throw new InvalidDataException($"Non-square or invalid DDS ({width}x{height}): {path}");
            int expectedBytes = 0;
            for (int m = 0; m < mips; m++)
            {
                int ms = Math.Max(1, width >> m);
                int blocks = ((ms + 3) / 4) * ((ms + 3) / 4);
                expectedBytes += blocks * 8;
            }
            byte[] body = new byte[all.Length - 128];
            if (body.Length != expectedBytes)
                throw new InvalidDataException($"DDS payload size mismatch in {path}: got {body.Length}, expected {expectedBytes} ({width}px x {mips} mips)");
            Buffer.BlockCopy(all, 128, body, 0, body.Length);
            return (width, mips, body);
        }

        private static Texture2D CreateBc1Texture2DFromDds(string ddsPath, bool isLinear, int aniso)
        {
            var (size, mipCount, body) = ReadDdsBc1(ddsPath);
            var tex = mipCount <= 1
                ? new Texture2D(size, size, TextureFormat.DXT1, mipChain: false, linear: isLinear)
                : new Texture2D(size, size, TextureFormat.DXT1, mipCount, isLinear);
            tex.LoadRawTextureData(body);
            tex.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            tex.filterMode = mipCount > 1 ? FilterMode.Trilinear : FilterMode.Bilinear;
            tex.wrapMode = TextureWrapMode.Repeat;
            tex.anisoLevel = mipCount > 1 ? aniso : 1;
            return tex;
        }

        private static Texture2DArray CreateBc1Texture2DArrayFromDds(string[] ddsPaths, bool isLinear, int aniso)
        {
            var first = ReadDdsBc1(ddsPaths[0]);
            var arr = first.mipCount <= 1
                ? new Texture2DArray(first.size, first.size, ddsPaths.Length, TextureFormat.DXT1, mipChain: false, linear: isLinear)
                : new Texture2DArray(first.size, first.size, ddsPaths.Length, TextureFormat.DXT1, first.mipCount, isLinear);
            for (int slice = 0; slice < ddsPaths.Length; slice++)
            {
                var (size, mipCount, body) = ReadDdsBc1(ddsPaths[slice]);
                if (size != first.size || mipCount != first.mipCount)
                    throw new InvalidDataException($"Mismatched slice dimensions in {ddsPaths[slice]}");
                int offset = 0;
                for (int mip = 0; mip < mipCount; mip++)
                {
                    int ms = Math.Max(1, size >> mip);
                    int blocks = ((ms + 3) / 4) * ((ms + 3) / 4);
                    int nbytes = blocks * 8;
                    byte[] levelBytes = new byte[nbytes];
                    Buffer.BlockCopy(body, offset, levelBytes, 0, nbytes);
                    arr.SetPixelData(levelBytes, mip, slice);
                    offset += nbytes;
                }
            }
            arr.Apply(updateMipmaps: false, makeNoLongerReadable: true);
            arr.filterMode = first.mipCount > 1 ? FilterMode.Trilinear : FilterMode.Bilinear;
            arr.wrapMode = TextureWrapMode.Repeat;
            arr.anisoLevel = first.mipCount > 1 ? aniso : 1;
            return arr;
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

        /// <summary>
        /// Creates a new asset or updates an existing asset in-place so Unity preserves its GUID
        /// and existing avatar material/prefab references never break on reimport.
        /// </summary>
        private static T SaveOrUpdateAsset<T>(T fresh, string path) where T : UnityEngine.Object
        {
            var existing = AssetDatabase.LoadAssetAtPath<T>(path);
            if (existing != null)
            {
                EditorUtility.CopySerialized(fresh, existing);
                UnityEngine.Object.DestroyImmediate(fresh);
                EditorUtility.SetDirty(existing);
                return existing;
            }
            AssetDatabase.CreateAsset(fresh, path);
            return fresh;
        }
    }
}
#endif
