#if UNITY_EDITOR
using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace VrcHybridNtc.Editor
{
    /// <summary>
    /// Creates a clean, zero-copyright interactive Unity 2022.3 preview scene with a
    /// procedural curved cloth swatch mesh (standard Unity 0..1 UVs, full normals & tangents).
    ///
    /// Requires no third-party avatar models or VRChat SDK packages. Use it to inspect
    /// imported Hybrid NTC materials up close (Mip 0) and across distance (Mip 1+ native BC1).
    /// </summary>
    public static class HybridNTCDemoPreview
    {
        [MenuItem("Tools/VRC Hybrid NTC/Create Demo Preview Scene")]
        public static void CreateDemoPreviewScene()
        {
            EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

            // Find an imported Hybrid NTC material automatically if one exists
            Material targetMat = null;
            foreach (string guid in AssetDatabase.FindAssets("t:Material HybridNTC"))
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                var m = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (m != null && m.shader != null && m.shader.name.Contains("HybridNTC"))
                {
                    targetMat = m;
                    break;
                }
            }

            var mesh = BuildCurvedSwatchMesh(widthMeters: 0.65f, heightMeters: 0.65f, curveDepth: 0.08f, segX: 48, segY: 24);
            var go = new GameObject("HybridNTC_CC0_ClothSwatch");
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            var mr = go.AddComponent<MeshRenderer>();
            mr.sharedMaterial = targetMat != null ? targetMat : new Material(Shader.Find("Standard"));

            // Frame the swatch cleanly with the Main Camera
            var cam = Camera.main;
            if (cam != null)
            {
                cam.transform.position = new Vector3(0f, 0f, -0.75f);
                cam.transform.LookAt(Vector3.zero);
                cam.backgroundColor = new Color(0.14f, 0.16f, 0.19f, 1f);
                cam.clearFlags = CameraClearFlags.SolidColor;
            }

            Selection.activeObject = targetMat != null ? (Object)targetMat : go;
            if (SceneView.lastActiveSceneView != null)
                SceneView.lastActiveSceneView.FrameSelected();

            Debug.Log(targetMat != null
                ? $"[VRC Hybrid NTC] Demo scene ready with material '{targetMat.name}'. Adjust _VariantIndex and zoom the camera in/out to inspect Mip 0 vs Mip 1+."
                : "[VRC Hybrid NTC] Demo swatch created. Import a bundle via Tools -> VRC Hybrid NTC -> Import Bundle Folder... and assign its Material to HybridNTC_CC0_ClothSwatch.");
        }

        private static Mesh BuildCurvedSwatchMesh(float widthMeters, float heightMeters, float curveDepth, int segX, int segY)
        {
            var verts = new List<Vector3>((segX + 1) * (segY + 1));
            var uvs = new List<Vector2>((segX + 1) * (segY + 1));
            var tris = new List<int>(segX * segY * 6);

            for (int j = 0; j <= segY; j++)
            {
                float v = (float)j / segY;
                float y = (v - 0.5f) * heightMeters;
                for (int i = 0; i <= segX; i++)
                {
                    float u = (float)i / segX;
                    float x = (u - 0.5f) * widthMeters;
                    float nx = 2f * u - 1f;
                    float z = -curveDepth * (1f - nx * nx);
                    verts.Add(new Vector3(x, y, z));
                    // Standard Unity UV orientation (v=0 bottom, v=1 top)
                    uvs.Add(new Vector2(u, v));
                    if (i < segX && j < segY)
                    {
                        int a = j * (segX + 1) + i;
                        int b = a + 1;
                        int c = a + segX + 1;
                        int d = c + 1;
                        tris.Add(a); tris.Add(c); tris.Add(b);
                        tris.Add(b); tris.Add(c); tris.Add(d);
                    }
                }
            }

            var mesh = new Mesh { name = "HybridNTC_CurvedSwatch_CC0" };
            mesh.SetVertices(verts);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(tris, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateTangents();
            mesh.RecalculateBounds();
            return mesh;
        }
    }
}
#endif
