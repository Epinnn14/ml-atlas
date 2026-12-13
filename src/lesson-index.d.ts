declare module "virtual:lesson-index" {
  const index: import("./content.ts").LessonMeta[];
  export default index;
  export const projects: import("./content.ts").ProjectMeta[];
}
