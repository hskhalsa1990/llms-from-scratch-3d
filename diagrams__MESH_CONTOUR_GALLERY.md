# 3D Mesh and Contour Gallery

20 rotating 360° GIFs: 10 3D meshes (icosphere, terrain and Delaunay triangulations, cylinder, cone, trefoil knot, Klein bottle, Enneper surface, catenoid, seashell) and 10 3D contour plots (Himmelblau, wall projections, filled slices, topographic stack, saddle level sets, 3D scalar-field slices, radial rings, Rosenbrock with a descent path, torus cross-sections, side-wall fills).

They use the same eight cinematic themes as the [Cinematic 3D Gallery](diagrams__CINEMATIC_GALLERY.md). Data are synthetic or computed from formulas, for illustration only.

<table>
<tr><td align="center"><img src="diagrams__mesh_contour__01_icosphere.gif" width="300" alt="Icosphere mesh"><br><sub>1. Icosphere mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__02_terrain.gif" width="300" alt="Terrain triangulation mesh"><br><sub>2. Terrain triangulation mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__03_delaunay_ring.gif" width="300" alt="Delaunay disk mesh"><br><sub>3. Delaunay disk mesh</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__04_cylinder.gif" width="300" alt="Cylinder mesh"><br><sub>4. Cylinder mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__05_cone.gif" width="300" alt="Cone mesh"><br><sub>5. Cone mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__06_trefoil.gif" width="300" alt="Trefoil knot tube mesh"><br><sub>6. Trefoil knot tube mesh</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__07_klein.gif" width="300" alt="Klein bottle (figure-8) mesh"><br><sub>7. Klein bottle (figure-8) mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__08_enneper.gif" width="300" alt="Enneper surface mesh"><br><sub>8. Enneper surface mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__09_catenoid.gif" width="300" alt="Catenoid mesh"><br><sub>9. Catenoid mesh</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__10_seashell.gif" width="300" alt="Seashell mesh"><br><sub>10. Seashell mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__11_himmelblau.gif" width="300" alt="Himmelblau contours"><br><sub>11. Himmelblau contours</sub></td><td align="center"><img src="diagrams__mesh_contour__12_three_walls.gif" width="300" alt="Contours projected on 3 walls"><br><sub>12. Contours projected on 3 walls</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__13_contourf_stack.gif" width="300" alt="Filled contour slices"><br><sub>13. Filled contour slices</sub></td><td align="center"><img src="diagrams__mesh_contour__14_topo.gif" width="300" alt="Topographic contour stack"><br><sub>14. Topographic contour stack</sub></td><td align="center"><img src="diagrams__mesh_contour__15_saddle.gif" width="300" alt="Saddle level sets"><br><sub>15. Saddle level sets</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__16_slices_field.gif" width="300" alt="Slices of a 3D scalar field"><br><sub>16. Slices of a 3D scalar field</sub></td><td align="center"><img src="diagrams__mesh_contour__17_radial.gif" width="300" alt="Radial contour rings"><br><sub>17. Radial contour rings</sub></td><td align="center"><img src="diagrams__mesh_contour__18_rosenbrock.gif" width="300" alt="Rosenbrock contours + descent path"><br><sub>18. Rosenbrock contours + descent path</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__19_torus_rings.gif" width="300" alt="Torus cross-section contours"><br><sub>19. Torus cross-section contours</sub></td><td align="center"><img src="diagrams__mesh_contour__20_side_projections.gif" width="300" alt="Ridge with side-wall contour fills"><br><sub>20. Ridge with side-wall contour fills</sub></td></tr>
</table>

Regenerate (run from this folder):

```bash
python generate_mesh_contour_gallery.py mesh_contour --frames 24
```

Gallery added by Harpreet Singh.
